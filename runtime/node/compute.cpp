#include "runtime/node/compute.h"

#include <cstring>
#include <expected>
#include <type_traits>
#include <utility>

#include "common/numbers.h"
#include "device/clock.h"
#include "model/step/inputs.h"
#include "protocol/base/overloaded.h"
#include "protocol/base/reduce.h"

using namespace device;
using namespace model;
using namespace protocol;

namespace runtime {

static std::vector<char> bytes_of(const std::vector<float> &values)
{
	const char *begin = reinterpret_cast<const char *>(values.data());
	return { begin, begin + values.size() * sizeof(float) };
}

static std::span<const float> floats_in(const std::vector<char> &bytes)
{
	return { reinterpret_cast<const float *>(bytes.data()), bytes.size() / sizeof(float) };
}

// What copying a KV cache's state goes over: its bytes are read, and written.
static uint64_t copied_bytes(const std::vector<char> &state) { return 2 * state.size(); }

// An event as the holder of the CPU changes: the step that is computed, this node's or, with the head's rows, another's
// (-1: none). A slice added is not said.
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
		return wait(common::narrow<uint8_t>(number), bytes_of(partial_sum), partial_sum.size() - own_floats);
	}
	// The stage before's handoff: this stage gives nothing of its own.
	bool wait_for_handoff(std::vector<float> &sum) override
	{
		own_floats_ = 0;
		return wait(handoff_allreduce, {}, sum.size());
	}
	// The CPU is held: the sum's bytes become its values.
	bool finish_sum(std::vector<float> &values) override
	{
		const std::vector<char> sum = std::move(sum_);
		// every node's own part, then what is added
		const size_t floats = values.size() + common::narrow<size_t>(compute_.plan_.layout.P - 1) * own_floats_;
		if (sum.size() != floats * sizeof(float)) {
			if (!sum.empty())  // else logged, as it could not be produced
				compute_.log_wrong("request {} step {}: a sum of {} bytes for {}",
					step_.job.run.request.str(), step_.job.step, sum.size(),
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
		compute_.answer(StageOutputComputed(step_.ticket, bytes_of(output)));
	}
	void give_handoff(std::vector<float> &&partial_sum) override
	{
		compute_.answer(PartialSumComputed(step_.ticket, handoff_allreduce, bytes_of(partial_sum)));
	}

private:
	bool wait(uint8_t number, std::vector<char> &&partial_sum, size_t added_floats)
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
	MidGraphYield(Step &step, const CoreEvents &events, ggml_backend_t step_backend)
		: step_(step),
		  events_(events)
	{
		backend = step_backend;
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
			  .loaded = [this](const ShardLoaded &loaded) { answer(loaded); } })
{
	if (plan.threads == 1)
		step_backend_.emplace(1);
	ops_thread_ = std::thread([this] { do_ops(); });
	others_thread_ = std::thread([this] { do_jobs_for_others(); });
}

RealCompute::~RealCompute()
{
	slot_.stop();  // a load under way yields the CPU, which the ops' thread may wait for
	{
		const std::lock_guard<std::mutex> lock(others_mutex_);
		is_stopping_ = true;
	}
	others_changed_.notify_all();
	others_thread_.join();
	push(DropKvCache{});
	{
		const std::lock_guard<std::mutex> lock(ops_mutex_);
		has_all_ops_ = true;
	}
	ops_changed_.notify_all();
	ops_thread_.join();
}

void RealCompute::start(Node &node) { node_ = &node; }

void RealCompute::answer(ComputeAnswer &&answer)
{
	gate_.post([this, answer = std::move(answer)]() mutable {
		node_->input(common::Time::from_ns(device_ns()), std::move(answer));
	});
}

template <class Work> void RealCompute::push(Work &&work)
{
	{
		const std::lock_guard<std::mutex> lock(ops_mutex_);
		const uint64_t number = ++op_count_;
		if constexpr (std::is_same_v<Work, DropKvCache>)
			first_wanted_op_ = number;
		ops_.push_back({ number, std::forward<Work>(work) });
	}
	ops_changed_.notify_all();
}

void RealCompute::compute_step(StepJob &&job)
{
	run_number_ = job.run.number;
	push(std::move(job));
}

void RealCompute::save_kv_cache(uint32_t run_number, const ValueName &snapshot, uint64_t bytes)
{
	if (run_number_ == run_number)
		push(SnapshotSave{ snapshot, bytes });
}

void RealCompute::load_kv_cache(const RunId &run, uint32_t kv_cache_version, const ValueName &snapshot)
{
	run_number_ = run.number;
	push(SnapshotLoad{ run.number, kv_cache_version, snapshot });
}

void RealCompute::make_kv_cache(ShardSlot::ShardOnCpu &shard)
{
	if (kv_cache_)
		return;
	kv_cache_ = std::make_unique<model::KvCache>();
	kv_cache_->init(*shard.model(), backend_.backend, plan_.settings.n_ctx);
}

// The storage may write it after this compute side has gone, so the answer goes by the gate, which is there longer.
void RealCompute::save_snapshot(const SnapshotSave &save, ShardSlot::ShardOnCpu &shard)
{
	if (!shard.runner() || !kv_cache_ || is_saving_snapshot_.exchange(true))
		return;
	std::vector<char> state;
	shard.runner()->work_outside_step([&] {
		state = kv_cache_->save();
		return copied_bytes(state);
	});
	if (!DiskStorage::fits_snapshot(state.size(), save.bytes)) {
		log_wrong("a snapshot of {} bytes does not fit the {} that {} is to have", state.size(), save.bytes,
			save.snapshot.str());
		is_saving_snapshot_ = false;
		return;
	}
	storage_.write_snapshot(save.snapshot, std::move(state), save.bytes, [this, &gate = gate_, save] {
		gate.post([this, save] {
			is_saving_snapshot_ = false;
			node_->input(common::Time::from_ns(device_ns()), SnapshotSaved(save.snapshot, save.bytes));
		});
	});
}

void RealCompute::load_snapshot(
	const SnapshotLoad &load, const std::optional<std::vector<char>> &state, ShardSlot::ShardOnCpu &shard)
{
	const Ticket ticket{ shard.load_epoch(), load.run_number, load.kv_cache_version, load.snapshot.step };
	bool ok = false;
	if (state && shard.runner()) {
		make_kv_cache(shard);
		shard.runner()->work_outside_step([&] {
			ok = kv_cache_->load(*state);
			return copied_bytes(*state);
		});
	}
	answer(KvCacheLoaded(ticket, load.snapshot, ok));
}

void RealCompute::compute_head(const RunId &run, int32_t step, std::vector<char> &&input)
{
	{
		const std::lock_guard<std::mutex> lock(others_mutex_);
		jobs_for_others_.push_back(HeadJob{ run, step, asked_load_epoch_, std::move(input) });
	}
	others_changed_.notify_all();
}

void RealCompute::add_slices(uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint8_t allreduce, int slice,
	std::vector<std::vector<char>> &&slices)
{
	if (run_number_ != run_number)
		return;
	{
		const std::lock_guard<std::mutex> lock(others_mutex_);
		jobs_for_others_.push_back(SliceJob{ { asked_load_epoch_, run_number, kv_cache_version, step },
			allreduce, slice, std::move(slices) });
	}
	others_changed_.notify_all();
}

void RealCompute::give_allreduce_input(
	uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint8_t allreduce, AllreduceInput &&input)
{
	if (run_number_ == run_number)
		allreduce_wait_.give({ kv_cache_version, allreduce, step }, std::move(input));
}

void RealCompute::drop_kv_cache(uint32_t run_number)
{
	if (run_number_ != run_number)
		return;
	{
		const std::lock_guard<std::mutex> lock(others_mutex_);
		std::erase_if(jobs_for_others_, [&](const JobForOthers &job) {
			const SliceJob *slices = std::get_if<SliceJob>(&job);
			return slices && slices->ticket.run_number == run_number;
		});
	}
	push(DropKvCache{});
	run_number_.reset();
}

void RealCompute::end_run(uint32_t run_number)
{
	{
		const std::lock_guard<std::mutex> lock(others_mutex_);
		std::erase_if(jobs_for_others_, [&](const JobForOthers &job) {
			const HeadJob *head = std::get_if<HeadJob>(&job);
			return head && head->run.number == run_number;
		});
	}
	drop_kv_cache(run_number);
}

void RealCompute::load_shard(int shard, uint32_t load_epoch)
{
	asked_load_epoch_ = load_epoch;
	if (run_number_)
		drop_kv_cache(*run_number_);
	const ShardSlot::Stored stored{ .weights = storage_.holds(shard),
		.tables = storage_.holds_tables(plan_.layout.stage(shard)) };
	slot_.load(shard, load_epoch, stored, [this] {
		const std::lock_guard<std::mutex> lock(ops_mutex_);
		return last_drop_done_ == first_wanted_op_;
	});
}

// ---------------------------------------------------------------- the thread of what other nodes wait for

// One job at a time, on the shard of the load epoch that it was asked for in. If another is loaded or loading by now
// nothing is done: the protocol has dropped what it asked of the shard before.
void RealCompute::do_jobs_for_others()
{
	for (;;) {
		JobForOthers job;
		{
			std::unique_lock<std::mutex> lock(others_mutex_);
			others_changed_.wait(lock, [&] { return is_stopping_ || !jobs_for_others_.empty(); });
			if (is_stopping_)
				return;
			job = std::move(jobs_for_others_.front());
			jobs_for_others_.pop_front();
		}
		std::visit(Overloaded{ [&](const HeadJob &head) { compute_head_rows(head); },
				   [&](const SliceJob &slices) { add_slices_of(slices); } },
			job);
	}
}

void RealCompute::compute_head_rows(const HeadJob &job)
{
	std::vector<char> best;
	slot_.with_cpu(cpu_turn_order(1), [&](ShardSlot::ShardOnCpu &shard) {
		if (!shard.runner() || shard.load_epoch() != job.load_epoch || !shard.model()->shard().has_head)
			return;
		const CoreEvents events(job.step);
		best = best_of_head(shard, floats_in(job.input), job.run.request, job.step);
	});
	if (!best.empty())
		answer(HeadPartialSumComputed({ job.load_epoch, job.run.number, 0, job.step }, std::move(best)));
}

// Every slice is as long as what is added of it, but the one of the job's rank, which has its own bytes first.
void RealCompute::add_slices_of(const SliceJob &job)
{
	const size_t count = job.slices.size(), slice = common::narrow<size_t>(job.slice);
	if (count < 2 || slice >= count) {
		log_wrong("run {} step {} all-reduce {}: slice {} of {} partial sums", job.ticket.run_number,
			job.ticket.step, job.allreduce, job.slice, count);
		return;
	}
	const size_t added_bytes = job.slices[(slice + 1) % count].size();
	std::vector<char> sum;
	slot_.with_cpu(cpu_turn_order(1), [&](ShardSlot::ShardOnCpu &shard) {
		if (shard.runner() && shard.load_epoch() == job.ticket.load_epoch)
			sum = add_partial_sums(shard, job.ticket, job.allreduce, added_bytes, job.slices);
	});
	if (!sum.empty())
		answer(SliceSumComputed(job.ticket, job.allreduce, job.slice, std::move(sum)));
}

// ---------------------------------------------------------------- whoever holds the CPU

// The best token of this shard's rows of the head on their input, and its logit: the head's partial sum. Empty
// (logged) if the input is not of the model's size.
std::vector<char> RealCompute::best_of_head(
	const ShardSlot::ShardOnCpu &shard, std::span<const float> input, const RequestId &request, int32_t step)
{
	const int n_embd = shard.model()->hp.n_embd;
	if (std::cmp_not_equal(input.size(), n_embd)) {
		log_wrong("request {} step {}: the head's input of {} floats, not {}", request.str(), step,
			input.size(), n_embd);
		return {};
	}
	std::vector<float> logits;
	shard.runner()->compute_head(input.data(), 1, logits);
	const ModelShard &rows = shard.model()->shard();
	const int row_count = common::narrow<int>(rows.head_hi - rows.head_lo);
	if (std::cmp_not_equal(logits.size(), row_count)) {
		log_wrong("request {} step {}: {} logits for {} rows", request.str(), step, logits.size(), row_count);
		return {};
	}
	int best = 0;
	shard.runner()->work_outside_step([&] {
		best = greedy(logits.data(), row_count);
		return logits.size() * sizeof(float);
	});
	return encode_argmax({ .token = common::narrow<int32_t>(rows.head_lo + best),
		.logit = logits[common::narrow<size_t>(best)] });
}

void RealCompute::record_graphs(const ShardSlot::ShardOnCpu &shard)
{
	if (!shard.runner())
		return;
	const GraphStats graphs = shard.runner()->graph_stats();
	const std::lock_guard<std::mutex> lock(graphs_mutex_);
	graphs_ = graphs;
}

// ---------------------------------------------------------------- the ops' thread

// The next op that is not left.
std::optional<RealCompute::ComputeOp> RealCompute::take_op()
{
	std::unique_lock<std::mutex> lock(ops_mutex_);
	for (;;) {
		ops_changed_.wait(lock, [&] { return !ops_.empty() || has_all_ops_; });
		if (ops_.empty())
			return std::nullopt;
		ComputeOp op = std::move(ops_.front());
		ops_.pop_front();
		if (op.number >= first_wanted_op_)
			return op;
	}
}

bool RealCompute::is_left(const ComputeOp &op)
{
	const std::lock_guard<std::mutex> lock(ops_mutex_);
	return op.number < first_wanted_op_;
}

void RealCompute::do_ops()
{
	while (const std::optional<ComputeOp> op = take_op()) {
		// The storage reads a snapshot before the CPU is taken: its time is not the core's.
		std::optional<std::vector<char>> snapshot_state;
		if (const SnapshotLoad *load = std::get_if<SnapshotLoad>(&op->work))
			snapshot_state = storage_.read_snapshot(load->snapshot, [&] { return !is_left(*op); });
		const StepJob *step = std::get_if<StepJob>(&op->work);
		slot_.with_cpu(cpu_turn_order(step ? step->token_count : 1), [&](ShardSlot::ShardOnCpu &shard) {
			if (is_left(*op))  // while it waited for the CPU
				return;
			std::visit(
				Overloaded{
					[&](const StepJob &job) { do_step(op->number, job, shard); },
					[&](const SnapshotSave &save) { save_snapshot(save, shard); },
					[&](const SnapshotLoad &load) { load_snapshot(load, snapshot_state, shard); },
					[&](const DropKvCache &) { finish_drop(op->number); },
				},
				op->work);
			record_graphs(shard);
		});
	}
}

void RealCompute::finish_drop(uint64_t op_number)
{
	kv_cache_.reset();  // its graphs go with it (KvCacheWatch)
	const std::lock_guard<std::mutex> lock(ops_mutex_);
	last_drop_done_ = op_number;
}

void RealCompute::do_step(uint64_t op_number, const StepJob &job, ShardSlot::ShardOnCpu &shard)
{
	if (!shard.runner())
		return;
	make_kv_cache(shard);
	Step step{ op_number, job, shard, { shard.load_epoch(), job.run.number, job.kv_cache_version, job.step } };
	std::optional<StepInput> input = take_input(step);
	if (!input)
		return;
	const CoreEvents events(step.job.step);
	StepExchange exchange(*this, step);
	MidGraphYield yield(step, events, step_backend_ ? step_backend_->backend : nullptr);
	const bool is_last_stage = step.shard.model()->shard().has_head_mix;
	const bool yields_token = is_last_stage && step.job.yields_token;
	input->skips_head = !yields_token;
	input->cpu_turn = step_backend_ ? &yield : nullptr;
	StepOutput output;
	step.began_at = device_ns();
	step.shard.runner()->run_step(*kv_cache_, *input, output, plan_.layout.P > 1 ? &exchange : nullptr);
	if (output.is_left) {  // at an all-reduce: the KV cache is half written
		kv_cache_.reset();
		if (exchange.is_sum_wrong())  // else the protocol dropped it itself
			lose_kv_cache(step);
		return;
	}
	StepResult result;
	if (yields_token) {
		// the head's input goes out at once, as every other shard's rows take it, then come this shard's rows
		answer(StageOutputComputed(step.ticket, bytes_of(output.head_input)));
		const std::optional<int32_t> token = choose_token(step, output.head_input);
		if (!token)
			return;
		result = { .has_token = true, .token = *token };
	} else if (!is_last_stage &&
		!exchange.has_given_stage_output())  // with a handoff it was given as soon as it was produced
		exchange.give_stage_output(output.hidden_state);
	count_step(step, output.times);
	answer(StepDone(step.ticket, result));
}

// What the job says, as the Runner takes it. Nothing if it is not what the step takes: the protocol is told that the KV
// cache is gone.
std::optional<StepInput> RealCompute::take_input(const Step &step)
{
	const StepJob &job = step.job;
	const Hparams &hparams = step.shard.model()->hp;
	const model::KvCache &kv_cache = *kv_cache_;
	const bool has_stage_before = step.shard.model()->shard().first > 0;
	if (kv_cache.n_past != job.first_position) {
		log_wrong("request {} step {} given at {}, the KV cache is at {}", step.job.run.request.str(), job.step,
			job.first_position, kv_cache.n_past);
		lose_kv_cache(step);
		return std::nullopt;
	}
	const size_t hidden_state_bytes =
		common::narrow<size_t>(stage_output_floats(hparams, plan_.layout.P) * job.token_count) * sizeof(float);
	const size_t rows_bytes = step.shard.runner()->are_rows_given()
		? step_rows_bytes(hparams, step.shard.model()->tables, job.token_count)
		: 0;
	if (std::cmp_not_equal(job.tokens.size(), job.token_count) ||
		(has_stage_before && job.hidden_state.size() != hidden_state_bytes) ||
		job.table_rows.size() != rows_bytes) {
		log_wrong("request {} step {}: {} tokens for {}, {} bytes of input, {} bytes of rows for {}",
			step.job.run.request.str(), job.step, job.tokens.size(), job.token_count,
			job.hidden_state.size(), job.table_rows.size(), rows_bytes);
		lose_kv_cache(step);
		return std::nullopt;
	}
	StepInput input;
	input.tokens = job.tokens.data();
	input.hidden_state = has_stage_before ? floats_in(job.hidden_state).data() : nullptr;
	input.token_count = job.token_count;
	input.next_has_same_size = job.next_has_same_size;
	input.next_tokens = job.next_tokens.empty() ? nullptr : job.next_tokens.data();
	input.next_token_count = common::narrow<int>(job.next_tokens.size());
	input.table_rows = rows_bytes ? &job.table_rows : nullptr;
	return input;
}

// The step's token: the best of every shard's rows of the head, at one more all-reduce. Nothing if the step is left
// there, or what came is not one.
std::optional<int32_t> RealCompute::choose_token(Step &step, const std::vector<float> &head_input)
{
	std::vector<char> best = best_of_head(step.shard, head_input, step.job.run.request, step.job.step);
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
		if (best_of_all->size() != local_argmax_bytes) {
			if (!best_of_all->empty())
				log_wrong("request {} step {}: the head's sum of {} bytes", step.job.run.request.str(),
					step.job.step, best_of_all->size());
			kv_cache_.reset();
			lose_kv_cache(step);
			return std::nullopt;
		}
		best = std::move(*best_of_all);
	}
	return decode_argmax(best.data()).token;
}

// Gives the step's partial sum of an all-reduce, and waits without the CPU for the sum. added_bytes: of a partial sum,
// how many are added. Nothing: the step is left. Empty: the partial sums that came could not be added.
std::optional<std::vector<char>> RealCompute::wait_for_sum(
	Step &step, uint8_t allreduce, std::vector<char> &&partial_sum, size_t added_bytes)
{
	if (!allreduce_wait_.begin(step.op_number, { step.ticket.kv_cache_version, allreduce, step.job.step }))
		return std::nullopt;
	answer(PartialSumComputed(step.ticket, allreduce, std::move(partial_sum)));
	std::optional<AllreduceInput> input;
	CoreEvents::log_idle();
	step.cpu_wait_ns += step.shard.with_cpu_released([&] { input = allreduce_wait_.wait(); });
	CoreEvents::log(step.job.step);
	if (!input)
		return std::nullopt;
	if (WholeSum *whole = std::get_if<WholeSum>(&*input))
		return std::move(whole->sum);
	// The protocol gets the sum too, once the device has it.
	std::vector<char> sum = add_partial_sums(
		step.shard, step.ticket, allreduce, added_bytes, std::get<PartialSums>(*input).partial_sums);
	if (!sum.empty())
		answer(SumComputed(step.ticket, allreduce, std::vector<char>(sum)));
	return sum;
}

std::vector<char> RealCompute::add_partial_sums(const ShardSlot::ShardOnCpu &shard, const Ticket &ticket,
	uint8_t allreduce, size_t added_bytes, const std::vector<std::vector<char>> &partial_sums)
{
	std::expected<std::vector<char>, std::string> sum;
	shard.runner()->work_outside_step([&] {
		sum = allreduce == head_allreduce ? best_argmax(partial_sums)
						  : sum_partial_sums(partial_sums, added_bytes);
		const size_t sum_bytes = sum ? sum->size() : 0;
		return (partial_sums.size() + 1) * sum_bytes;  // read, and written
	});
	if (!sum || sum->empty()) {
		log_wrong("run {} step {} all-reduce {}: {}", ticket.run_number, ticket.step, allreduce,
			sum.error_or(""));
		return {};
	}
	return std::move(*sum);
}

// The step could not be done: the protocol is told that the KV cache is gone, and an event says so.
void RealCompute::lose_kv_cache(const Step &step)
{
	log_own(common::Line("kv_cache_lost").put("run", step.ticket.run_number).str());
	answer(KvCacheLost({ step.ticket.load_epoch, step.ticket.run_number, step.ticket.kv_cache_version }));
}

void RealCompute::count_step(const Step &step, const StepTimes &times)
{
	StepCounts &counts = step.job.token_count > 1 ? prompt_counts_ : decode_counts_;
	const uint64_t waited_ns = times.wait_ns + step.head_wait_ns;
	counts.steps++;
	counts.tokens += common::narrow<uint64_t>(step.job.token_count);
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
