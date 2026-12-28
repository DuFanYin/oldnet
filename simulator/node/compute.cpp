// The made-up compute side (compute.h). model/fake_values.h produces its values. A step is one stretch of compute more
// than it has all-reduces. At each all-reduce it waits for the stage's partial sums (give_allreduce_input), and
// meanwhile the CPU goes to another run's step (cpu_turn_order). With a handoff (ModelOnLayout::has_handoff), a
// step waits for the sum of the stage before it computes anything. The stage that hands off gives its output as soon as
// that is produced (ModelOnLayout::after_output_ns), and its partial sum of the handoff at the end of the step. It
// checks that the protocol keeps to the contract of ComputeSide and records a failure where it does not. Its answers
// reach the protocol a little later, as a real one's do (FakeModel::max_callback_delay_ms).
#include "simulator/node/compute.h"
#include "simulator/model/fake_model.h"
#include "simulator/model/fake_values.h"

#include <algorithm>
#include <cstring>
#include <expected>
#include <format>
#include <string>

using namespace protocol;

namespace simulator {

namespace {

// How soon when_core_is_free() looks again if the core has no work that ends later and still is not free: inputs wait
// for it, or the node is stopped.
constexpr uint64_t core_look_again_ns = 1000;

// Whether a gets the core before b: the one with fewer tokens does. The head rows for another node count as a step of
// one token; first_ready() takes them before a step of as many, because another stage waits for them.
bool goes_before(const FakeComputeState::FakeStep &a, const FakeComputeState::FakeStep &b)
{
	return cpu_turn_order(a.job.token_count) < cpu_turn_order(b.job.token_count);
}

bool are_of_one_size(const std::vector<std::vector<char>> &partial_sums)
{
	return std::all_of(partial_sums.begin(), partial_sums.end(),
		[&](const std::vector<char> &partial_sum) { return partial_sum.size() == partial_sums[0].size(); });
}

// The sizes as text, in the order of the ranks.
std::string describe_sizes(const std::vector<std::vector<char>> &values)
{
	std::string text;
	for (const std::vector<char> &value : values)
		text += std::format("{}{}", text.empty() ? "" : ", ", value.size());
	return text.empty() ? "none" : text;
}

// Whether these can be the same slice of each rank's partial sum. They are equally long, except that the rank with the
// slice's number puts its own bytes before it.
bool are_slices_of_one_sum(const std::vector<std::vector<char>> &slices, uint32_t slice, size_t own_bytes)
{
	if (slices.size() <= slice || slices[slice].size() < own_bytes)
		return false;
	const size_t added = slices[slice].size() - own_bytes;
	for (size_t rank = 0; rank < slices.size(); rank++)
		if (slices[rank].size() != added + (rank == slice ? own_bytes : 0))
			return false;
	return true;
}

}  // namespace

// ---- what the protocol asks

void FakeCompute::compute_step(StepJob &&job)
{
	WorkMeter::OutsideSection outside(device_.meter);
	const uint32_t run_number = job.run.number, request = env_.number_in_run(job.run.request);
	const char *refused = refusal(job);
	if (refused)
		env_.record.record_failed_check(device_.name(),
			std::format("request {} step {} asked of the compute side {}", request, job.step, refused));
	FakeStep step;
	step.job = std::move(job);
	step.number = ++serial_;
	step.is_ready = true;
	step.times.started_at = step.waiting_since = env_.queue.now;
	// On a stage that reads tables, a node whose storage held the tables when it loaded its shard first reads the
	// step's rows from there, with its CPU free meanwhile. For any other node the rows came with the step.
	const int stage = env_.layout.stage(shard);
	const bool reads_rows = env_.layout.reads_tables(stage) && are_tables_loaded;
	const bool needs_rows = env_.layout.reads_tables(stage) && !are_tables_loaded;
	uint64_t rows_ns = 0;
	if (!refused) {
		check_rows(request, step.job, needs_rows);
		if (reads_rows)
			rows_ns = rows_read_ns(step.job.token_count);
		step.is_reading_rows = rows_ns > 0;
		// If its storage has obtained the tables since, the rows were read from there and not by another node.
		if (needs_rows && !storage_.tables.count(stage))
			counts.remote_row_count++;
		if (env_.model.waits_for_handoff(stage))
			wait_for_handoff(step);
		step.is_ready = !step.is_reading_rows && !step.is_waiting;
	}
	const uint64_t step_number = step.number;
	steps[run_number] = std::move(step);
	if (rows_ns)
		device_.add_storage_job(
			StorageTier::step, [rows_ns] { return rows_ns; }, [this, run_number, step_number] {
			if (FakeStep *reading = find_step(run_number, step_number)) {
				reading->is_reading_rows = false;
				make_ready_if_complete(*reading);
			}
		});
	schedule();
}

const char *FakeCompute::refusal(const StepJob &job) const
{
	if (is_loading || !is_loaded)
		return "without its shard loaded";
	if (steps.count(job.run.number))
		return "while a step of it is being computed";
	const auto reference = env_.references.find(env_.number_in_run(job.run.request));
	if (reference != env_.references.end() && job.step > reference->second.last_step())
		return "beyond its last step";
	return nullptr;
}

void FakeCompute::check_rows(uint32_t request, const StepJob &job, bool needs_rows)
{
	const uint64_t bytes = needs_rows ? env_.config.model.rows_bytes(job.token_count) : 0;
	if (job.table_rows.size() != bytes)
		env_.record.record_failed_check(device_.name(),
			std::format("request {} step {}: {} bytes of table rows given, the step needs {}", request,
				job.step, job.table_rows.size(), bytes));
}

uint64_t FakeCompute::rows_read_ns(int token_count) const
{
	return device_.spec.storage.duration_ns(
		env_.config.model.row_count(token_count), env_.config.model.rows_bytes(token_count));
}

// Computes this shard's head rows for a step of another node. A run has at most one such job at a time.
void FakeCompute::compute_head(const RunId &run, int32_t step, std::vector<char> &&input)
{
	WorkMeter::OutsideSection outside(device_.meter);
	const char *refused = nullptr;
	if (is_loading || !is_loaded)
		refused = "without its shard loaded";
	else if (heads.count(run.number))
		refused = "while the head of it is being computed";
	else if (env_.layout.is_last_stage(shard))
		refused = "on the last stage";
	if (refused) {
		env_.record.record_failed_check(device_.name(),
			std::format("request {} step {}: the head's rows asked of the compute side {}",
				env_.number_in_run(run.request), step, refused));
		return;
	}
	FakeStep rows;
	rows.job.run = run;
	rows.job.step = step;
	rows.job.token_count = 1;
	rows.job.hidden_state = std::move(input);
	rows.is_head_job = true;
	rows.number = ++serial_;
	rows.is_ready = true;
	heads[run.number] = std::move(rows);
	schedule();
}

void FakeCompute::give_allreduce_input(
	uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, AllreduceInput &&input)
{
	WorkMeter::OutsideSection outside(device_.meter);
	FakeStep *waiting = waiting_at(run_number, kv_cache_version, step, allreduce);
	switch (input.kind) {
	case AllreduceInput::Kind::partial_sums:
		add(waiting, step, allreduce, input.partial_sums);
		return;
	case AllreduceInput::Kind::slice:
		// If no step waits there is nothing to add: how many bytes of a slice are own is known from the step
		// alone.
		if (waiting)
			add_slice(*waiting, input.slice, input.partial_sums);
		return;
	case AllreduceInput::Kind::sum:
		if (waiting)
			take_sum(*waiting, input.sum);
		return;
	}
}

// Drops the run's KV cache and the step under way. The run's head rows use no KV cache and stay.
void FakeCompute::drop_kv_cache(uint32_t run_number)
{
	WorkMeter::OutsideSection outside(device_.meter);
	if (const auto step = steps.find(run_number); step != steps.end())
		maybe_answer_dropped_step(step->second);
	kv_caches.erase(run_number);
	steps.erase(run_number);
}

void FakeCompute::end_run(uint32_t run_number)
{
	drop_kv_cache(run_number);
	WorkMeter::OutsideSection outside(device_.meter);
	heads.erase(run_number);
}

// Loads a shard. The shard before it goes, with every KV cache, step and head job. A shard that the storage does not
// hold is not read, and the load fails. If a load is replaced by a later one, its read still ends and is answered with
// its own load epoch, but it changes nothing (load_number).
void FakeCompute::load_shard(int loaded_shard, uint32_t epoch)
{
	WorkMeter::OutsideSection outside(device_.meter);
	for (const auto &[run_number, step] : steps)
		maybe_answer_dropped_step(step);
	kv_caches.clear();
	steps.clear();
	heads.clear();
	is_loading = true;
	is_loaded = false;
	shard = loaded_shard;
	load_epoch = epoch;
	load_number = ++serial_;
	const int stage = env_.layout.stage(shard);
	are_tables_loaded = storage_.tables.count(stage) > 0;
	const bool is_stored = storage_.shards.count(shard) > 0;
	const bool is_warm =
		env_.config.model.is_first_load_free && device_.incarnation == 1 && env_.queue.now < s_to_ns(1);
	const uint64_t bytes = env_.model.shape.stages[(size_t)stage].weights_bytes;
	const uint64_t read_ns = is_stored && !is_warm ? device_.spec.storage.duration_ns(1, bytes) : 0;
	auto done = [this, number = load_number, loaded_shard, epoch] { load_done(number, loaded_shard, epoch); };
	if (read_ns)
		device_.add_storage_job(StorageTier::others, [read_ns] { return read_ns; }, std::move(done));
	else
		device_.call_after(0, std::move(done));
}

void FakeCompute::load_done(uint64_t number, int loaded_shard, uint32_t epoch)
{
	const bool has_weights =
		storage_.shards.count(loaded_shard) > 0;  // as the storage holds it now, after the read
	if (load_number == number) {
		is_loading = false;
		is_loaded = has_weights;
		schedule();
	}
	device_.give_compute_answer_later([this, epoch, has_weights](Node &node) {
		node.input(device_.local_time(), ComputeAnswer::loaded(epoch, has_weights));
	});
}

// ---- the core

void FakeCompute::schedule()
{
	give_cpu();
	write_core_event();
}

// Writes the event `core` when the core turns to another step (-1: to none). The node's own events say which step it is
// at, but not whether it computes or waits.
void FakeCompute::write_core_event()
{
	const int32_t at = is_busy ? running_step : no_step;
	if (at == last_reported_step)
		return;
	last_reported_step = at;
	env_.record.write_event(device_.name(), common::Line("core").put("step", at == no_step ? -1 : at));
}

// Gives the CPU to the ready step that goes first, and takes it from the step being computed if that one goes later.
void FakeCompute::give_cpu()
{
	// Until a stretch begins, no low-priority work is on the core.
	if (!is_busy)
		device_.core.end_low_work();
	if (is_loading || is_hung)
		return;
	FakeStep *next = first_ready();
	if (!next)
		return;
	if (is_busy) {
		FakeStep *current = computing();
		// A step that was dropped meanwhile keeps the core to the end of its stretch.
		if (!current || !goes_before(*next, *current))
			return;
		interrupt(*current);
	}
	begin_stretch(*next);
}

FakeCompute::FakeStep *FakeCompute::first_ready()
{
	FakeStep *first = nullptr;
	for (auto *jobs : { &heads, &steps })
		for (auto &[run_number, step] : *jobs)
			if (step.is_ready && (!first || goes_before(step, *first)))
				first = &step;
	return first;
}

FakeCompute::FakeStep *FakeCompute::computing()
{
	for (auto *jobs : { &heads, &steps })
		if (const auto job = jobs->find(running_run);
			job != jobs->end() && job->second.number == running_step_number)
			return &job->second;
	return nullptr;
}

void FakeCompute::interrupt(FakeStep &step)
{
	// What the core has done of it so far.
	const uint64_t computed = std::min(running_ns, device_.core.idle_ns(running_since, env_.queue.now));
	step.remaining_ns = running_ns - computed;
	step.is_ready = true;
	is_busy = false;
	// The end that was scheduled for this stretch no longer counts.
	stretch_number = ++serial_;
}

void FakeCompute::begin_stretch(FakeStep &step)
{
	if (!step.has_begun && !step.is_head_job)
		begin(step);
	step.is_ready = false;
	step.has_begun = true;
	is_busy = true;
	running_run = step.job.run.number;
	running_step_number = step.number;
	running_step = step.job.step;
	stretch_number = ++serial_;
	running_since = env_.queue.now;
	running_ns = stretch_ns(step);
	step.remaining_ns.reset();
	device_.core.begin_low_work(running_since);
	end_stretch_at(device_.core.low_work_ends_at(running_since, running_ns));
}

uint64_t FakeCompute::stretch_ns(const FakeStep &step) const
{
	if (step.remaining_ns)
		return *step.remaining_ns;
	const device::DeviceSlowdown device_slowdown =
		env_.devices.slowdown_of(env_.devices.kind_or_nominal(device_.id));
	if (step.is_head_job || step.part == FakeStep::Part::head_rows)
		return (uint64_t)(env_.config.model.head_ms * 1e6 * device_slowdown.read_ratio);
	const int stage = env_.layout.stage(shard);
	const double stretch_of_step = env_.model.compute_stretch_ns(stage, step.job.token_count, device_slowdown);
	const bool is_at_handoff =
		env_.model.has_handoff(stage) && step.allreduces_done == env_.model.stage_allreduce_count(stage);
	if (!is_at_handoff)
		return (uint64_t)stretch_of_step;
	// The last two stretches are divided differently: up to the stage's output, then the rest (go_on).
	const double after_output_ns = env_.model.after_output_ns(stage, step.job.token_count, device_slowdown);
	return (uint64_t)(step.part == FakeStep::Part::handoff_partial_sum ? after_output_ns
									   : 2 * stretch_of_step - after_output_ns);
}

// Looks at the stretch at that time. It is done then, unless the core was given high-priority work meanwhile.
void FakeCompute::end_stretch_at(uint64_t at)
{
	device_.call_after(at - env_.queue.now, [this, number = stretch_number] { stretch_done(number); });
}

void FakeCompute::stretch_done(uint64_t of_stretch)
{
	if (!is_busy || stretch_number != of_stretch)
		return;
	if (const uint64_t end = device_.core.low_work_ends_at(running_since, running_ns); end > env_.queue.now) {
		end_stretch_at(end);
		return;
	}
	is_busy = false;
	FakeStep *step = computing();
	if (step && step->is_head_job)
		head_done(running_run);
	else if (step)
		go_on(*step);
	schedule();
}

void FakeCompute::when_core_is_free(std::function<void()> &&callback)
{
	if (device_.is_core_free()) {
		device_.call_after(0, std::move(callback));
		return;
	}
	const uint64_t now = env_.queue.now, free_at = device_.core.free_at();
	device_.call_after(free_at > now ? free_at - now : core_look_again_ns,
		[this, callback = std::move(callback)]() mutable { when_core_is_free(std::move(callback)); });
}

// ---- a step, from its start to its end

void FakeCompute::begin(FakeStep &step)
{
	const StepJob &job = step.job;
	const uint32_t request = env_.number_in_run(job.run.request);
	const FakeKvCache empty{
		.position_count = 0, .hash = empty_kv_cache_hash(shard, request), .request = job.run.request
	};
	const FakeKvCache &kv_cache = kv_caches.try_emplace(job.run.number, empty).first->second;
	if (kv_cache.position_count != job.first_position)
		env_.record.record_failed_check(device_.name(),
			std::format("request {} step {} begins at position {}, the KV cache holds {}", request,
				job.step, job.first_position, kv_cache.position_count));
	step.hash = step_input_hash(
		job.first_position, job.tokens, job.hidden_state.empty() ? 0 : digest(job.hidden_state));
	if (env_.layout.P < 2)
		step.hash = mix64(step.hash, kv_cache.hash);
	step.has_begun = true;
}

// The step first waits for the sum of the handoff from the stage before. It has no partial sum of its own: the empty
// one tells the protocol that the step waits (protocol/io/compute.h).
void FakeCompute::wait_for_handoff(FakeStep &step)
{
	begin(step);
	step.is_waiting = true;
	step.allreduce = handoff_allreduce;
	step.own_bytes = 0;
	device_.give_compute_answer_later([this, ticket = ticket_of(step.job)](Node &node) {
		node.input(device_.local_time(), ComputeAnswer::partial_sum(ticket, handoff_allreduce, {}));
	});
}

void FakeCompute::make_ready_if_complete(FakeStep &step)
{
	if (step.is_reading_rows || step.is_waiting)
		return;
	step.is_ready = true;
	schedule();
}

void FakeCompute::go_on(FakeStep &step)
{
	const int stage = env_.layout.stage(shard);
	const bool are_stage_sums_done = step.allreduces_done >= env_.model.stage_allreduce_count(stage);
	const bool has_head = env_.layout.is_last_stage(shard) && step.job.yields_token;
	if (are_stage_sums_done && has_head && step.part != FakeStep::Part::head_rows)
		give_head_input(step);
	else if (are_stage_sums_done && step.part != FakeStep::Part::handoff_partial_sum &&
		env_.model.after_output_ns(stage, step.job.token_count) > 0)
		give_output(step);
	else if (step.allreduces_done >= env_.model.allreduce_count(shard, step.job.yields_token))
		finish(step.job.run.number);
	else
		wait_at_allreduce(step);
}

// The last stage's layers are done. The protocol gets the head's input at once, because the head rows of every other
// shard need it. Then this shard computes its own head rows.
void FakeCompute::give_head_input(FakeStep &step)
{
	step.part = FakeStep::Part::head_rows;
	step.is_ready = true;
	if (env_.layout.S <= 1)
		return;
	std::vector<char> head_input =
		make_value(head_input_hash(step.hash), env_.config.model.head_input_bytes_per_token);
	device_.give_compute_answer_later(
		[this, ticket = ticket_of(step.job), head_input = std::move(head_input)](Node &node) mutable {
		node.input(device_.local_time(), ComputeAnswer::stage_output(ticket, std::move(head_input)));
	});
}

// The stage's output is produced and given at once. Its partial sum of the handoff is computed after that.
void FakeCompute::give_output(FakeStep &step)
{
	step.part = FakeStep::Part::handoff_partial_sum;
	step.is_ready = true;
	std::vector<char> output =
		make_value(hidden_state_hash(step.hash), env_.model.output_bytes_per_token() * step.job.token_count);
	device_.give_compute_answer_later(
		[this, ticket = ticket_of(step.job), output = std::move(output)](Node &node) mutable {
		node.input(device_.local_time(), ComputeAnswer::stage_output(ticket, std::move(output)));
	});
}

// Gives this shard's partial sum at the step's next all-reduce and waits for the sum.
void FakeCompute::wait_at_allreduce(FakeStep &step)
{
	const int stage = env_.layout.stage(shard), allreduce = step.allreduces_done;
	std::vector<char> partial_sum;
	if (allreduce < env_.model.stage_allreduce_count(stage)) {
		const AllreduceBytes &bytes_per_token =
			env_.model.shape.stages[(size_t)stage].allreduces[(size_t)allreduce];
		const size_t size = (bytes_per_token.own + bytes_per_token.added) * step.job.token_count;
		const uint64_t hash = partial_sum_hash(kv_caches[step.job.run.number].hash, step.hash, allreduce);
		step.own_bytes = bytes_per_token.own * step.job.token_count;
		step.allreduce = (uint32_t)allreduce;
		partial_sum = make_partial_sum(hash, size, step.own_bytes, env_.layout.P);
	} else {
		// The head's all-reduce: the best token of this shard's head rows, all of it own bytes.
		partial_sum = encode_argmax(best_row(head_input_digest(step)));
		step.own_bytes = partial_sum.size();
		step.allreduce = head_allreduce;
	}
	step.allreduces_done++;
	step.is_waiting = true;
	step.waiting_since = env_.queue.now;
	device_.give_compute_answer_later([this, ticket = ticket_of(step.job), allreduce = step.allreduce,
						  partial_sum = std::move(partial_sum)](Node &node) mutable {
		node.input(device_.local_time(), ComputeAnswer::partial_sum(ticket, allreduce, std::move(partial_sum)));
	});
}

// Ends a step. The KV cache takes it in. The protocol gets the stage's output, unless it already has it, then the
// partial sum of the handoff if there is one, and then the end of the step, with its token if there is one.
void FakeCompute::finish(uint32_t run_number)
{
	const FakeStep step = std::move(steps[run_number]);
	steps.erase(run_number);
	FakeKvCache &kv_cache = kv_caches[run_number];
	const int stage = env_.layout.stage(shard), token_count = step.job.token_count;
	const bool is_last_stage = env_.layout.is_last_stage(shard);
	std::vector<char> output, handoff;  // empty: none
	if (!is_last_stage && step.part != FakeStep::Part::handoff_partial_sum)
		output = make_value(hidden_state_hash(step.hash), env_.model.output_bytes_per_token() * token_count);
	// Produced from the KV cache as it was when the step began, like the step's other partial sums.
	if (env_.model.has_handoff(stage)) {
		const size_t size = env_.model.shape.stages[(size_t)stage].handoff.added * token_count;
		handoff = make_partial_sum(
			partial_sum_hash(kv_cache.hash, step.hash, handoff_allreduce), size, 0, env_.layout.P);
	}
	kv_cache.hash = next_kv_cache_hash(kv_cache.hash, step.hash);
	kv_cache.position_count = step.job.first_position + token_count;
	const uint32_t request = env_.number_in_run(step.job.run.request);
	keep_times(request, step);
	check_kv_cache(request, step.job.step, kv_cache.hash);
	StepResult result;
	if (is_last_stage && step.job.yields_token) {
		result.has_token = true;
		// With one shard the head has no all-reduce.
		result.token = env_.layout.S < 2 ? best_row(head_input_digest(step)).token : step.token;
	}
	counts.step_count++;
	device_.give_compute_answer_later([this, ticket = ticket_of(step.job), result, output = std::move(output),
						  handoff = std::move(handoff)](Node &node) mutable {
		if (!output.empty())
			node.input(device_.local_time(), ComputeAnswer::stage_output(ticket, std::move(output)));
		if (!handoff.empty())
			node.input(device_.local_time(),
				ComputeAnswer::partial_sum(ticket, handoff_allreduce, std::move(handoff)));
		node.input(device_.local_time(), ComputeAnswer::done(ticket, std::move(result)));
	});
}

// The KV cache must be the reference's, bit for bit.
void FakeCompute::check_kv_cache(uint32_t request, int32_t step, uint64_t hash)
{
	const auto reference = env_.references.find(request);
	if (reference == env_.references.end() || step >= (int32_t)reference->second.kv_cache_hashes.size())
		return;
	if (reference->second.kv_cache_hashes[step][shard] != hash)
		env_.record.record_failed_check(device_.name(),
			std::format("request {} step {} on shard {}: the KV cache is not the reference's", request,
				step, shard));
}

// With several nodes a shard, only the first node of each is timed. Those are counterparts and ask one another.
void FakeCompute::keep_times(uint32_t request, const FakeStep &step)
{
	const bool is_first_of_its_shard = device_.id < env_.layout.S;
	if (!env_.step_times || !is_first_of_its_shard)
		return;
	std::vector<SimulatedStepTimes::StageStepTimes> &by_stage = env_.step_times->steps[{ request, step.job.step }];
	by_stage.resize((size_t)env_.layout.G);
	SimulatedStepTimes::StageStepTimes &kept = by_stage[(size_t)env_.layout.stage(shard)];
	kept = step.times;
	kept.ended_at = env_.queue.now;
	kept.node = device_.id;
}

// The head rows for another node are computed. The protocol gets the best token of them.
void FakeCompute::head_done(uint32_t run_number)
{
	const FakeStep rows = std::move(heads[run_number]);
	heads.erase(run_number);
	std::vector<char> best = encode_argmax(best_row(digest(rows.job.hidden_state)));
	// They belong to no KV cache (0).
	const Ticket ticket{
		.load_epoch = load_epoch, .run_number = run_number, .kv_cache_version = 0, .step = rows.job.step
	};
	device_.give_compute_answer_later([this, ticket, best = std::move(best)](Node &node) mutable {
		node.input(device_.local_time(), ComputeAnswer::head_partial_sum(ticket, std::move(best)));
	});
}

LocalArgmax FakeCompute::best_row(uint64_t head_input_digest) const
{
	return simulator::fake_argmax(head_input_digest, shard, env_.layout.S, env_.config.model.vocab_size);
}

uint64_t FakeCompute::head_input_digest(const FakeStep &step) const
{
	return digest_of_value(head_input_hash(step.hash), env_.config.model.head_input_bytes_per_token);
}

FakeCompute::FakeStep *FakeCompute::find_step(uint32_t run_number, uint64_t step_number)
{
	const auto step = steps.find(run_number);
	return step != steps.end() && step->second.number == step_number ? &step->second : nullptr;
}

// ---- what a step waiting at an all-reduce is given

FakeCompute::FakeStep *FakeCompute::waiting_at(
	uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint32_t allreduce)
{
	const auto found = steps.find(run_number);
	if (found == steps.end())
		return nullptr;
	FakeStep &of_run = found->second;
	const bool is_this_step = of_run.job.kv_cache_version == kv_cache_version && of_run.job.step == step;
	return is_this_step && of_run.is_waiting && of_run.allreduce == allreduce ? &of_run : nullptr;
}

// Adds the partial sums of an all-reduce as protocol/base/reduce.h says. They must be of one size, and they are checked
// even if no step waits. The waiting step says how many bytes of each are own. At the head's all-reduce the sum is the
// best token of all. The result depends on the partial sums alone. The step goes on with the sum, and the protocol gets
// it at once, before the step's next partial sum.
void FakeCompute::add(
	FakeStep *waiting, int32_t step, uint32_t allreduce, const std::vector<std::vector<char>> &partial_sums)
{
	std::expected<std::vector<char>, std::string> sum;
	if (allreduce == head_allreduce) {
		sum = best_argmax(partial_sums);
	} else if (!partial_sums.empty() && are_of_one_size(partial_sums)) {
		const size_t size = partial_sums[0].size(), own = std::min(waiting ? waiting->own_bytes : 0, size);
		const auto add_all = [this](char *out, const std::vector<const char *> &added_bytes, size_t added) {
			sum_by_slices(out, added_bytes, added, env_.layout.P);
		};
		sum = sum_partial_sums_with(partial_sums, size - own, add_all);
		if (sum && sum->size() < 8)
			sum->resize(8);
	}
	if (!sum || sum->size() < 8) {
		const uint32_t request = waiting ? env_.number_in_run(waiting->job.run.request) : 0;
		const std::string why = sum.error_or("");
		env_.record.record_failed_check(device_.name(),
			std::format("request {} step {} all-reduce {}: the partial sums given cannot be added, their "
				    "sizes are {}{}{}",
				request, step, allreduce, describe_sizes(partial_sums), why.empty() ? "" : ": ", why));
		return;
	}
	if (!waiting)
		return;
	device_.call_after(0, [this, ticket = ticket_of(waiting->job), allreduce, sum = *sum]() mutable {
		give_sum(ticket, allreduce, std::move(sum));
	});
	take_sum(*waiting, *sum);
}

// Adds one slice of the partial sums. The protocol gets that slice of the sum at once, with the own bytes of the
// slice's rank before it. The step still waits for the whole sum.
void FakeCompute::add_slice(const FakeStep &waiting, uint32_t slice, const std::vector<std::vector<char>> &slices)
{
	const uint32_t allreduce = waiting.allreduce;
	if (allreduce == head_allreduce || !are_slices_of_one_sum(slices, slice, waiting.own_bytes)) {
		env_.record.record_failed_check(device_.name(),
			std::format("request {} step {} all-reduce {}: the slices given cannot be slice {} of one sum, "
				    "their sizes are {} and {} bytes of it are the rank's own",
				env_.number_in_run(waiting.job.run.request), waiting.job.step, allreduce, slice,
				describe_sizes(slices), waiting.own_bytes));
		return;
	}
	const size_t added = slices[slice].size() - waiting.own_bytes;
	const auto add_whole = [](char *out, const std::vector<const char *> &whole_slices, size_t size) {
		sum_range(out, whole_slices, 0, size);
	};
	std::vector<char> sum = sum_partial_sums_with(slices, added, add_whole).value();
	when_core_is_free([this, ticket = ticket_of(waiting.job), allreduce, sum = std::move(sum)]() mutable {
		give_sum(ticket, allreduce, std::move(sum));
	});
}

void FakeCompute::take_sum(FakeStep &waiting, const std::vector<char> &sum)
{
	if (sum.size() < 8)
		return;
	const uint64_t waited = env_.queue.now - waiting.waiting_since;
	waiting.is_waiting = false;
	if (waiting.allreduce == handoff_allreduce) {
		waiting.times.handoff_wait_ns += waited;
	} else {
		waiting.times.allreduce_wait_ns += waited;
		waiting.times.allreduce_wait_count++;
	}
	// The handoff's sum too: it goes in before the step's first stretch.
	if (waiting.allreduce != head_allreduce) {
		waiting.hash = mix64(waiting.hash, digest_of_sum(sum, waiting.own_bytes, env_.layout.P));
		make_ready_if_complete(waiting);
		return;
	}
	memcpy(&waiting.token, sum.data(), 4);
	device_.call_after(0, [this, run_number = waiting.job.run.number, step_number = waiting.number] {
		if (find_step(run_number, step_number)) {
			finish(run_number);
			schedule();
		}
	});
}

// ---- its answers

Ticket FakeCompute::ticket_of(const StepJob &job) const
{
	return { .load_epoch = load_epoch,
		.run_number = job.run.number,
		.kv_cache_version = job.kv_cache_version,
		.step = job.step };
}

void FakeCompute::give_sum(const Ticket &ticket, uint32_t allreduce, std::vector<char> &&sum)
{
	device_.give_answer([this, ticket, allreduce, sum = std::move(sum)]() mutable {
		device_.node->input(device_.local_time(), ComputeAnswer::sum(ticket, allreduce, std::move(sum)));
	});
}

// A step that the protocol no longer wants still answers now and then, as a real compute side finishes what it began.
// The answer carries the KV cache version the step was given, and wrong data.
void FakeCompute::maybe_answer_dropped_step(const FakeStep &step)
{
	const double probability = env_.config.bugs.dropped_step_answer_probability;
	if (probability <= 0 || !step.has_begun || device_.callback_random.uniform() >= probability)
		return;
	counts.dropped_step_answer_count++;
	const uint64_t delay = (uint64_t)(env_.config.model.step_ms * 1e6 * device_.callback_random.uniform());
	const uint64_t wrong = step.hash ^ 0x5a5a5a5a5a5a5a5aULL;
	device_.call_after(delay,
		[this, ticket = ticket_of(step.job), allreduce = step.allreduces_done,
			token_count = step.job.token_count, yields_token = step.job.yields_token, wrong] {
		device_.give_answer([this, ticket, allreduce, token_count, yields_token, wrong] {
			answer_dropped_step(ticket, allreduce, token_count, yields_token, wrong);
		});
	});
}

// The answers that the step still had to give from that all-reduce on, made for the shard that the node is on by then.
void FakeCompute::answer_dropped_step(
	const Ticket &ticket, int allreduce, int token_count, bool yields_token, uint64_t running_hash)
{
	Node &node = *device_.node;
	const int stage = env_.layout.stage(shard);
	if (allreduce < env_.model.stage_allreduce_count(stage)) {
		const AllreduceBytes &bytes_per_token =
			env_.model.shape.stages[(size_t)stage].allreduces[(size_t)allreduce];
		const size_t size = (bytes_per_token.own + bytes_per_token.added) * token_count;
		node.input(device_.local_time(),
			ComputeAnswer::partial_sum(ticket, (uint32_t)allreduce, make_value(running_hash, size)));
	}
	StepResult result;
	if (!env_.layout.is_last_stage(shard)) {
		const size_t size = env_.model.output_bytes_per_token() * token_count;
		node.input(device_.local_time(),
			ComputeAnswer::stage_output(ticket, make_value(hidden_state_hash(running_hash), size)));
	} else if (yields_token) {
		result.has_token = true;
		result.token = (int32_t)(running_hash % (uint64_t)env_.config.model.vocab_size);
	}
	node.input(device_.local_time(), ComputeAnswer::done(ticket, std::move(result)));
}

// ---- broken on purpose

void FakeCompute::corrupt_kv_caches()
{
	for (auto &[run_number, kv_cache] : kv_caches)
		kv_cache.hash ^= 1;
}

}  // namespace simulator
