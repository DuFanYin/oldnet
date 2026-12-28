#include "runtime/node/compute.h"

#include <algorithm>
#include <cstring>
#include <expected>

#include "device/clock.h"
#include "model/step/inputs.h"
#include "protocol/base/reduce.h"

using namespace device;
using namespace model;
using namespace protocol;

namespace runtime {

// the model's handoff, as the protocol numbers it
static_assert(model::handoff_number == protocol::handoff_allreduce);

static std::vector<char> bytes_of(const std::vector<float> &values)
{
	const char *begin = reinterpret_cast<const char *>(values.data());
	return { begin, begin + values.size() * sizeof(float) };
}

// An event as who holds the CPU changes: the step it computes for, its own node's or, with the head's rows, another's.
// The node's own events say which step it is at, but not whether it computes or waits for others. (A slice added while
// its step waits is not said: some tens of us.)
class RealCompute::CoreEvents {
public:
	explicit CoreEvents(int32_t step)
		: step_(step)
	{
		log_busy();
	}
	~CoreEvents() { log_idle(); }
	CoreEvents(const CoreEvents &) = delete;
	CoreEvents &operator=(const CoreEvents &) = delete;

	static void log(int32_t step) { log_own(common::Line("core").put("step", step).str()); }
	void log_busy() const { log(step_); }
	static void log_idle() { log(-1); }

private:
	const int32_t step_;
};

// ---------------------------------------------------------------- a step's exchanges

class RealCompute::StepExchange final : public Communicator {
public:
	StepExchange(RealCompute &compute, Step &step)
		: compute_(compute),
		  step_(step)
	{
	}
	bool has_given_stage_output() const { return has_given_stage_output_; }
	bool is_sum_wrong() const { return is_sum_wrong_; }  // not of the all-reduce it came for: the step is left

	bool exchange_sum(uint32_t number, std::vector<float> &partial_sum, size_t own_floats) override
	{
		own_floats_ = own_floats;
		return wait(number, bytes_of(partial_sum), partial_sum.size() - own_floats);
	}
	// The stage before's handoff: this stage gives nothing of its own.
	bool wait_for_handoff(std::vector<float> &sum) override
	{
		own_floats_ = 0;
		return wait(handoff_allreduce, {}, sum.size());
	}
	// The CPU is held: the sum's bytes become its values.
	bool finish_sum(uint32_t, std::vector<float> &values) override
	{
		const std::vector<char> sum = std::move(sum_);
		// every node's own part, then what is added
		const size_t floats = values.size() + (size_t)(compute_.plan_.layout.P - 1) * own_floats_;
		if (sum.size() != floats * sizeof(float)) {
			if (!sum.empty())  // else logged, as it could not be produced
				compute_.log_wrong("request {} step {}: a sum of {} bytes for {}",
					step_.request.run.request.str(), step_.job.step, sum.size(),
					floats * sizeof(float));
			is_sum_wrong_ = true;
			return false;
		}
		values.resize(floats);
		memcpy(values.data(), sum.data(), sum.size());
		return true;
	}
	void give_stage_output(const std::vector<float> &output) override
	{
		has_given_stage_output_ = true;
		compute_.answer(ComputeAnswer::stage_output(step_.ticket, bytes_of(output)));
	}
	void give_handoff(std::vector<float> &&partial_sum) override
	{
		compute_.answer(ComputeAnswer::partial_sum(step_.ticket, handoff_allreduce, bytes_of(partial_sum)));
	}

private:
	bool wait(uint32_t number, std::vector<char> &&partial_sum, size_t added_floats)
	{
		std::optional<std::vector<char>> sum =
			compute_.wait_for_sum(step_, number, std::move(partial_sum), added_floats * sizeof(float));
		if (sum)
			sum_ = std::move(*sum);
		return sum.has_value();
	}

	RealCompute &compute_;
	Step &step_;
	size_t own_floats_ = 0;  // of the partial sum: this node's own part
	std::vector<char> sum_;  // empty: it could not be produced
	bool has_given_stage_output_ = false, is_sum_wrong_ = false;
};

// Between two ops of a graph the CPU goes to a step that is to go first.
class RealCompute::MidGraphYield final : public CpuTurn {
public:
	MidGraphYield(Step &step, const CoreEvents &events)
		: step_(step),
		  events_(events)
	{
		backend = step.request.backend;
	}
	bool is_wanted() override { return step_.shard.is_outranked(); }
	void yield() override
	{
		const uint64_t since = device_ns();
		events_.log_idle();
		step_.shard.yield();
		events_.log_busy();
		step_.cpu_wait_ns += device_ns() - since;
	}

private:
	Step &step_;
	const CoreEvents &events_;
};

// ---------------------------------------------------------------- the loop's thread

RealCompute::RealCompute(const RunPlan &plan, int id, InputGate &gate, DiskStorage &storage,
	StorageThread &storage_thread, MakeComputeDevice make_device)
	: plan_(plan),
	  id_(id),
	  gate_(gate),
	  storage_(storage),
	  backend_(plan.threads),
	  slot_(plan, id, backend_.backend, cpu_, storage_thread, std::move(make_device),
		  { .log = [](const std::string &line) { log_own(line); },
			  .loaded = [this](uint32_t load_epoch, bool is_ok) {
				  answer(ComputeAnswer::loaded(load_epoch, is_ok));
			  } })
{
	head_thread_ = std::thread([this] { compute_heads(); });
}

RealCompute::~RealCompute()
{
	slot_.stop();  // a load under way yields the CPU, which the requests' threads may wait for
	{
		const std::lock_guard<std::mutex> lock(head_mutex_);
		is_stopping_ = true;
	}
	head_changed_.notify_all();
	head_thread_.join();
	end_requests();
	for (const auto &request : ending_)
		request->thread.join();
}

void RealCompute::start(Node &node) { node_ = &node; }

void RealCompute::answer(ComputeAnswer &&answer)
{
	gate_.post([this, answer = std::move(answer)]() mutable { node_->input(device_ns(), std::move(answer)); });
}

std::shared_ptr<RealCompute::RequestThread> RealCompute::request_of(const RunId &run)
{
	std::shared_ptr<RequestThread> &request = requests_[run.number];
	if (!request) {
		request = std::make_shared<RequestThread>();
		request->run = run;
		request->thread = std::thread([this, request] { this->run(*request); });
	}
	return request;
}

// With no step, what the request was asked before is left.
void RealCompute::push(RequestThread &request, std::optional<StepJob> &&job)
{
	const uint64_t number = ++op_count_;
	{
		const std::lock_guard<std::mutex> lock(request.mutex);
		if (!job)
			request.first_wanted_op = number;
		request.ops.push_back({ number, std::move(job) });
	}
	request.changed.notify_all();
}

void RealCompute::end_requests()
{
	for (auto &[number, request] : requests_) {
		push(*request, std::nullopt);
		ending_.push_back(request);
	}
	requests_.clear();
}

void RealCompute::join_finished()
{
	std::erase_if(ending_, [](const std::shared_ptr<RequestThread> &request) {
		if (!request->is_finished)
			return false;
		request->thread.join();
		return true;
	});
}

void RealCompute::compute_step(StepJob &&job)
{
	join_finished();
	const std::shared_ptr<RequestThread> request = request_of(job.run);
	push(*request, std::move(job));
}

void RealCompute::compute_head(const RunId &run, int32_t step, std::vector<char> &&input)
{
	{
		const std::lock_guard<std::mutex> lock(head_mutex_);
		head_jobs_.push_back({ run, step, asked_load_epoch_, std::move(input) });
	}
	head_changed_.notify_all();
}

void RealCompute::give_allreduce_input(
	uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, AllreduceInput &&input)
{
	if (const auto it = requests_.find(run_number); it != requests_.end())
		it->second->allreduce_wait.give({ kv_cache_version, allreduce, step }, std::move(input));
}

void RealCompute::drop_kv_cache(uint32_t run_number)
{
	join_finished();
	const auto it = requests_.find(run_number);
	if (it == requests_.end())
		return;
	push(*it->second, std::nullopt);
	ending_.push_back(it->second);
	requests_.erase(it);
}

void RealCompute::end_run(uint32_t run_number)
{
	{
		const std::lock_guard<std::mutex> lock(head_mutex_);
		std::erase_if(head_jobs_, [&](const HeadJob &job) { return job.run.number == run_number; });
	}
	drop_kv_cache(run_number);
}

void RealCompute::load_shard(int shard, uint32_t load_epoch)
{
	join_finished();
	asked_load_epoch_ = load_epoch;
	end_requests();
	slot_.load(shard, load_epoch, storage_.holds(shard), storage_.holds_tables(plan_.layout.stage(shard)),
		[requests = ending_] {
		return std::all_of(requests.begin(), requests.end(),
			[](const auto &request) { return request->is_finished.load(); });
	});
}

// ---------------------------------------------------------------- the head's thread

// The rows of one head at a time, on the shard of the load epoch that they were asked for in. If another is loaded or
// loading by now there are none: the protocol has dropped what it asked of the shard before.
void RealCompute::compute_heads()
{
	for (;;) {
		HeadJob job;
		{
			std::unique_lock<std::mutex> lock(head_mutex_);
			head_changed_.wait(lock, [&] { return is_stopping_ || !head_jobs_.empty(); });
			if (is_stopping_)
				return;
			job = std::move(head_jobs_.front());
			head_jobs_.pop_front();
		}
		std::vector<char> best;
		slot_.with_cpu(cpu_turn_order(1), [&](ShardSlot::ShardOnCpu &shard) {
			if (!shard.runner() || shard.load_epoch() != job.load_epoch || !shard.model()->shard.has_head)
				return;
			const CoreEvents events(job.step);
			best = best_of_head(shard, (const float *)job.input.data(), job.input.size() / sizeof(float),
				job.run.request, job.step);
		});
		if (!best.empty())
			answer(ComputeAnswer::head_partial_sum(
				{ job.load_epoch, job.run.number, 0, job.step }, std::move(best)));
	}
}

// ---------------------------------------------------------------- whoever holds the CPU

// The best token of this shard's rows of the head on their input, and its logit: 8 bytes, the head's partial sum. Empty
// (logged) if the input is not of the model's size.
std::vector<char> RealCompute::best_of_head(
	const ShardSlot::ShardOnCpu &shard, const float *input, size_t floats, const RequestId &request, int32_t step)
{
	const int n_embd = shard.model()->hp.n_embd;
	if (floats != (size_t)n_embd) {
		log_wrong("request {} step {}: the head's input of {} floats, not {}", request.str(), step, floats,
			n_embd);
		return {};
	}
	std::vector<float> logits;
	shard.runner()->compute_head(input, 1, logits);
	const ModelShard &rows = shard.model()->shard;
	const int row_count = (int)(rows.head_hi - rows.head_lo);
	if ((int)logits.size() != row_count) {
		log_wrong("request {} step {}: {} logits for {} rows", request.str(), step, logits.size(), row_count);
		return {};
	}
	int best = 0;
	shard.runner()->work_outside_step([&] {
		best = greedy(logits.data(), row_count);
		return (uint64_t)row_count * sizeof(float);
	});
	const int32_t token = (int32_t)(rows.head_lo + best);
	std::vector<char> entry(8);
	memcpy(entry.data(), &token, 4);
	memcpy(entry.data() + 4, &logits[best], 4);
	return entry;
}

void RealCompute::record_graphs(const ShardSlot::ShardOnCpu &shard)
{
	if (!shard.runner())
		return;
	const GraphStats graphs = shard.runner()->graph_stats();
	const std::lock_guard<std::mutex> lock(graphs_mutex_);
	graphs_ = graphs;
}

// ---------------------------------------------------------------- a request's thread

// The next op that is not left.
RealCompute::ComputeOp RealCompute::take_op(RequestThread &request)
{
	std::unique_lock<std::mutex> lock(request.mutex);
	for (;;) {
		request.changed.wait(lock, [&] { return !request.ops.empty(); });
		ComputeOp op = std::move(request.ops.front());
		request.ops.pop_front();
		if (op.number >= request.first_wanted_op)
			return op;
	}
}

void RealCompute::run(RequestThread &request)
{
	std::optional<CpuBackend> backend;
	if (plan_.threads == 1)
		request.backend = backend.emplace(1).backend;
	bool is_over = false;
	while (!is_over) {
		const ComputeOp op = take_op(request);
		slot_.with_cpu(cpu_turn_order(op.job ? op.job->token_count : 1), [&](ShardSlot::ShardOnCpu &shard) {
			{
				const std::lock_guard<std::mutex> lock(request.mutex);
				if (op.number < request.first_wanted_op)  // left while it waited for the CPU
					return;
			}
			if (!op.job) {
				request.kv_cache.reset();  // its graphs go with it (KvCacheWatch)
				is_over = true;
			} else if (shard.runner()) {
				if (!request.kv_cache) {
					request.kv_cache = std::make_unique<model::KvCache>();
					request.kv_cache->init(*shard.model(), backend_.backend, plan_.settings.n_ctx);
				}
				const Ticket ticket{ shard.load_epoch(), request.run.number, op.job->kv_cache_version,
					op.job->step };
				do_step({ request, op.number, *op.job, shard, ticket });
			}
			record_graphs(shard);
		});
	}
	request.is_finished = true;
}

void RealCompute::do_step(Step &&step)
{
	std::optional<StepInput> input = take_input(step);
	if (!input)
		return;
	const CoreEvents events(step.job.step);
	StepExchange exchange(*this, step);
	MidGraphYield yield(step, events);
	const bool is_last_stage = step.shard.model()->shard.has_head_mix;
	const bool yields_token = is_last_stage && step.job.yields_token;
	input->skips_head = !yields_token;
	input->cpu_turn = step.request.backend ? &yield : nullptr;
	StepOutput output;
	step.began_at = device_ns();
	step.shard.runner()->run_step(*step.request.kv_cache, *input, output, plan_.layout.P > 1 ? &exchange : nullptr);
	if (output.is_left) {  // at an all-reduce: the KV cache is half written
		step.request.kv_cache.reset();
		if (exchange.is_sum_wrong())  // else the protocol dropped it itself
			lose_kv_cache(step);
		return;
	}
	StepResult result;
	if (yields_token) {
		// the head's input goes out at once, as every other shard's rows take it, then come this shard's rows
		answer(ComputeAnswer::stage_output(step.ticket, bytes_of(output.head_input)));
		const std::optional<int32_t> token = choose_token(step, output.head_input);
		if (!token)
			return;
		result = { .has_token = true, .token = *token };
	} else if (!is_last_stage &&
		!exchange.has_given_stage_output())  // with a handoff it was given as soon as it was produced
		exchange.give_stage_output(output.hidden_state);
	count_step(step, output.times);
	answer(ComputeAnswer::done(step.ticket, std::move(result)));
}

// What the job says, as the Runner takes it. Nothing if it is not what the step takes: the protocol is told that the KV
// cache is gone.
std::optional<StepInput> RealCompute::take_input(const Step &step)
{
	const StepJob &job = step.job;
	const Hparams &hparams = step.shard.model()->hp;
	const model::KvCache &kv_cache = *step.request.kv_cache;
	const bool has_stage_before = step.shard.spec().first > 0;
	if (kv_cache.n_past != job.first_position) {
		log_wrong("request {} step {} given at {}, the KV cache is at {}", step.request.run.request.str(),
			job.step, job.first_position, kv_cache.n_past);
		lose_kv_cache(step);
		return std::nullopt;
	}
	const size_t hidden_state_bytes =
		(size_t)stage_output_floats(hparams, plan_.layout.P) * job.token_count * sizeof(float);
	const size_t rows_bytes = step.shard.runner()->are_rows_given()
		? step_rows_bytes(hparams, step.shard.model()->tables, job.token_count)
		: 0;
	if ((int)job.tokens.size() != job.token_count ||
		(has_stage_before && job.hidden_state.size() != hidden_state_bytes) ||
		job.table_rows.size() != rows_bytes) {
		log_wrong("request {} step {}: {} tokens for {}, {} bytes of input, {} bytes of rows for {}",
			step.request.run.request.str(), job.step, job.tokens.size(), job.token_count,
			job.hidden_state.size(), job.table_rows.size(), rows_bytes);
		lose_kv_cache(step);
		return std::nullopt;
	}
	StepInput input;
	input.tokens = job.tokens.data();
	input.hidden_state = has_stage_before ? (const float *)job.hidden_state.data() : nullptr;
	input.token_count = job.token_count;
	input.next_has_same_size = job.next_has_same_size;
	input.next_tokens = job.next_tokens.empty() ? nullptr : job.next_tokens.data();
	input.next_token_count = (int)job.next_tokens.size();
	input.table_rows = rows_bytes ? &job.table_rows : nullptr;
	return input;
}

// The step's token: the best of every shard's rows of the head, at one more all-reduce. Nothing if the step is left
// there, or what came is not one.
std::optional<int32_t> RealCompute::choose_token(Step &step, const std::vector<float> &head_input)
{
	std::vector<char> best =
		best_of_head(step.shard, head_input.data(), head_input.size(), step.request.run.request, step.job.step);
	if (best.empty()) {
		lose_kv_cache(step);
		return std::nullopt;
	}
	if (plan_.layout.S > 1) {
		const uint64_t since = device_ns();
		std::optional<std::vector<char>> best_of_all = wait_for_sum(step, head_allreduce, std::move(best), 0);
		step.head_wait_ns = device_ns() - since;
		if (!best_of_all)
			return std::nullopt;
		if (best_of_all->size() != 8) {
			if (!best_of_all->empty())
				log_wrong("request {} step {}: the head's sum of {} bytes",
					step.request.run.request.str(), step.job.step, best_of_all->size());
			step.request.kv_cache.reset();
			lose_kv_cache(step);
			return std::nullopt;
		}
		best = std::move(*best_of_all);
	}
	int32_t token;
	memcpy(&token, best.data(), 4);
	return token;
}

// Gives the step's partial sum of an all-reduce, and waits without the CPU for the sum. added_bytes: of a partial sum,
// how many are added. Nothing: the step is left. Empty: the partial sums that came could not be added.
std::optional<std::vector<char>> RealCompute::wait_for_sum(
	Step &step, uint32_t allreduce, std::vector<char> &&partial_sum, size_t added_bytes)
{
	AllreduceWait &wait = step.request.allreduce_wait;
	if (!wait.begin(step.op_number, { step.ticket.kv_cache_version, allreduce, step.job.step }))
		return std::nullopt;
	answer(ComputeAnswer::partial_sum(step.ticket, allreduce, std::move(partial_sum)));
	std::optional<AllreduceInput> input;
	CoreEvents::log_idle();
	step.cpu_wait_ns += step.shard.with_cpu_released([&](auto with_cpu) {
		for (;;) {
			std::optional<AllreduceInput> came = wait.wait();
			if (!came || !AllreduceWait::is_slice(*came)) {
				input = std::move(came);
				return;
			}
			with_cpu([&] {
				const size_t slice_bytes =
					slice_range(added_bytes, (int)came->slice, plan_.layout.P).size;
				add_partial_sums(step, allreduce, slice_bytes, came->partial_sums);
			});
		}
	});
	CoreEvents::log(step.job.step);
	if (!input)
		return std::nullopt;
	if (input->kind == AllreduceInput::Kind::sum)
		return std::move(input->sum);
	return add_partial_sums(step, allreduce, added_bytes, input->partial_sums);
}

// Adds the partial sums of an all-reduce, or a slice of each, and gives the sum to the protocol too, once the device
// has it. added_bytes: of each, how many are added. Empty (logged): they cannot be.
std::vector<char> RealCompute::add_partial_sums(
	const Step &step, uint32_t allreduce, size_t added_bytes, const std::vector<std::vector<char>> &partial_sums)
{
	std::expected<std::vector<char>, std::string> sum;
	step.shard.runner()->work_outside_step([&] {
		sum = allreduce == head_allreduce ? best_argmax(partial_sums)
						  : sum_partial_sums(partial_sums, added_bytes);
		const size_t sum_bytes = sum ? sum->size() : 0;
		return (uint64_t)(partial_sums.size() + 1) * sum_bytes;  // read, and written
	});
	if (!sum || sum->empty()) {
		log_wrong("request {} step {} all-reduce {}: {}", step.request.run.request.str(), step.job.step,
			allreduce, sum.error_or(""));
		return {};
	}
	answer(ComputeAnswer::sum(step.ticket, allreduce, std::vector<char>(*sum)));
	return std::move(*sum);
}

// The step could not be done: the protocol is told that the KV cache is gone, and an event says so.
void RealCompute::lose_kv_cache(const Step &step)
{
	log_own(common::Line("kv_cache_lost").put("run", step.ticket.run_number).str());
	answer(ComputeAnswer::kv_cache_lost(
		{ step.ticket.load_epoch, step.ticket.run_number, step.ticket.kv_cache_version }));
}

void RealCompute::count_step(const Step &step, const StepTimes &times)
{
	StepCounts &counts = step.job.token_count > 1 ? prompt_counts_ : decode_counts_;
	const uint64_t waited_ns = times.wait_ns + step.head_wait_ns;
	counts.steps++;
	counts.tokens += (uint64_t)step.job.token_count;
	counts.compute_ns += device_ns() - step.began_at - waited_ns;
	counts.allreduce_ns += waited_ns - step.cpu_wait_ns;
	counts.cpu_ns += step.cpu_wait_ns;
#define X(n) counts.n += times.n;
	STEP_TIMES_COUNTED(X)
#undef X
}

// ---------------------------------------------------------------- what is said of it

size_t RealCompute::graphs_kept_bytes() const
{
	const std::lock_guard<std::mutex> lock(graphs_mutex_);
	return graphs_.bytes;
}

std::string RealCompute::counts_line() const
{
	GraphStats graphs;
	{
		const std::lock_guard<std::mutex> lock(graphs_mutex_);
		graphs = graphs_;
	}
	return common::Line("counts steps")
		.add(decode_counts_, "decode_")
		.add(prompt_counts_, "prompt_")
		.add(graphs, "graphs_")
		.str();
}

}  // namespace runtime
