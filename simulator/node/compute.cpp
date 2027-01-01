#include "simulator/node/compute.h"
#include "common/numbers.h"
#include "common/time.h"
#include "protocol/base/overloaded.h"
#include "simulator/model/fake_model.h"
#include "simulator/model/fake_values.h"

#include <algorithm>
#include <cstring>
#include <expected>
#include <format>
#include <optional>
#include <string>
#include <utility>
#include <variant>

using namespace protocol;

namespace simulator {

namespace {

// How soon when_core_is_free() looks again if the core's work has ended and it still is not free: inputs wait for it.
constexpr Duration core_look_again_after = Duration::from_ns(1000);

// The step with fewer tokens gets the core first. The head rows for another node count as a step of one token.
bool goes_before(const FakeComputeState::FakeStep &a, const FakeComputeState::FakeStep &b)
{
	return cpu_turn_order(a.job.token_count) < cpu_turn_order(b.job.token_count);
}

bool are_of_one_size(const std::vector<std::vector<char>> &partial_sums)
{
	return std::all_of(partial_sums.begin(), partial_sums.end(),
		[&](const std::vector<char> &partial_sum) { return partial_sum.size() == partial_sums[0].size(); });
}

std::string describe_sizes(const std::vector<std::vector<char>> &values)
{
	std::string text;
	for (const std::vector<char> &value : values)
		text += std::format("{}{}", text.empty() ? "" : ", ", value.size());
	return text.empty() ? "none" : text;
}

// The same slice of each rank's partial sum is equally long, except that the rank with the slice's number puts its own
// bytes before it.
bool are_slices_of_one_sum(const std::vector<std::vector<char>> &slices, size_t slice, size_t own_bytes)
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
	const std::optional<std::string_view> refusal = find_refusal(job);
	if (refusal)
		env_.record.record_failed_check(device_.name(),
			std::format("request {} step {} asked of the compute side {}",
				env_.number_in_run(job.run.request), job.step, *refusal));
	FakeStep &step = steps[job.run.number];
	step = {};
	step.job = std::move(job);
	step.number = ++serial_;
	step.is_ready = true;
	if (!refusal)
		wait_for_inputs(step);
	schedule();
}

void FakeCompute::wait_for_inputs(FakeStep &step)
{
	const int stage = env_.layout.stage(shard);
	const bool takes_rows = env_.layout.reads_tables(stage);
	const bool needs_rows = takes_rows && !are_tables_loaded;
	check_rows(step.job, needs_rows);
	// If its storage has obtained the tables since, the rows came from there and not from another node.
	if (needs_rows && !storage_.tables.contains(stage))
		counts.remote_row_step_count++;
	if (env_.model.waits_for_handoff(stage))
		wait_for_handoff(step);
	if (takes_rows && are_tables_loaded)
		read_rows(step);
	step.is_ready = !step.is_reading_rows && !step.wait;
}

std::optional<std::string_view> FakeCompute::find_refusal(const StepJob &job) const
{
	if (weights != Weights::loaded)
		return "without its shard loaded";
	if (steps.count(job.run.number))
		return "while a step of it is being computed";
	const auto reference = env_.references.find(env_.number_in_run(job.run.request));
	if (reference != env_.references.end() && job.step > reference->second.last_step())
		return "beyond its last step";
	return std::nullopt;
}

std::optional<std::string_view> FakeCompute::find_head_refusal(uint32_t run_number) const
{
	if (weights != Weights::loaded)
		return "without its shard loaded";
	if (heads.count(run_number))
		return "while the head of it is being computed";
	if (env_.layout.is_last_stage(shard))
		return "on the last stage";
	return std::nullopt;
}

void FakeCompute::check_rows(const StepJob &job, bool needs_rows)
{
	const uint64_t bytes = needs_rows ? env_.config.model.rows_bytes(job.token_count) : 0;
	if (job.table_rows.size() != bytes)
		env_.record.record_failed_check(device_.name(),
			std::format("request {} step {}: {} bytes of table rows given, the step needs {}",
				env_.number_in_run(job.run.request), job.step, job.table_rows.size(), bytes));
}

void FakeCompute::read_rows(FakeStep &step)
{
	const FakeModel &model = env_.config.model;
	const uint64_t read_ns = device_.spec.storage.duration_ns(
		model.row_count(step.job.token_count), model.rows_bytes(step.job.token_count));
	if (read_ns == 0)
		return;
	step.is_reading_rows = true;
	device_.add_storage_job(Priority::step, [read_ns] { return read_ns; },
		[this, run_number = step.job.run.number, step_number = step.number] {
		if (FakeStep *reading = find_step(run_number, step_number)) {
			reading->is_reading_rows = false;
			make_ready_if_complete(*reading);
		}
	});
}

void FakeCompute::compute_head(const RunId &run, int32_t step, std::vector<char> &&input)
{
	WorkMeter::OutsideSection outside(device_.meter);
	if (const std::optional<std::string_view> refusal = find_head_refusal(run.number)) {
		env_.record.record_failed_check(device_.name(),
			std::format("request {} step {}: the head's rows asked of the compute side {}",
				env_.number_in_run(run.request), step, *refusal));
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
	uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint8_t allreduce, AllreduceInput &&input)
{
	WorkMeter::OutsideSection outside(device_.meter);
	FakeStep *waiting = find_waiting(run_number, kv_cache_version, step, allreduce);
	std::visit(Overloaded{
			   [&](PartialSums &given) { add(waiting, step, allreduce, given.partial_sums); },
			   [&](WholeSum &given) {
		if (waiting)
			take_sum(*waiting, given.sum);
	},
		   },
		input);
}

// Of a step that the run no longer computes nothing is added: its answer would be dropped.
void FakeCompute::add_slices(uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint8_t allreduce, int slice,
	std::vector<std::vector<char>> &&slices)
{
	WorkMeter::OutsideSection outside(device_.meter);
	const auto found = steps.find(run_number);
	if (found == steps.end())
		return;
	const StepJob &job = found->second.job;
	if (job.kv_cache_version != kv_cache_version || job.step != step)
		return;
	const size_t of_slice = common::narrow<size_t>(slice);
	const std::optional<size_t> own_bytes = own_bytes_at(job, allreduce);
	if (!own_bytes || !are_slices_of_one_sum(slices, of_slice, *own_bytes)) {
		env_.record.record_failed_check(device_.name(),
			std::format("request {} step {} all-reduce {}: the slices given cannot be slice {} of one sum, "
				    "their sizes are {} and {} bytes of it are the rank's own",
				env_.number_in_run(job.run.request), step, allreduce, slice, describe_sizes(slices),
				own_bytes.value_or(0)));
		return;
	}
	const auto add_whole = [](char *out, const std::vector<const char *> &whole_slices, size_t size) {
		sum_range(out, whole_slices, 0, size);
	};
	std::vector<char> sum = sum_partial_sums_with(slices, slices[of_slice].size() - *own_bytes, add_whole).value();
	when_core_is_free([this, ticket = ticket_of(job), allreduce, slice, sum = std::move(sum)]() mutable {
		device_.give_answer([this, ticket, allreduce, slice, sum = std::move(sum)]() mutable {
			device_.node->input(
				device_.local_time(), SliceSumComputed(ticket, allreduce, slice, std::move(sum)));
		});
	});
}

// How many bytes of the step's partial sum of an all-reduce are its own (nullopt: it has none that goes in slices).
std::optional<size_t> FakeCompute::own_bytes_at(const StepJob &job, uint8_t allreduce) const
{
	if (allreduce == handoff_allreduce)
		return 0;
	const int stage = env_.layout.stage(shard);
	if (allreduce >= env_.model.stage_allreduce_count(stage))
		return std::nullopt;
	return env_.model.shape.stages[stage].allreduces[allreduce].of_tokens(job.token_count).own;
}

// The run's head rows use no KV cache and stay.
void FakeCompute::drop_kv_cache(uint32_t run_number)
{
	WorkMeter::OutsideSection outside(device_.meter);
	if (const auto step = steps.find(run_number); step != steps.end())
		maybe_answer_dropped_step(step->second);
	kv_caches.erase(run_number);
	steps.erase(run_number);
	if (const auto load = kv_cache_loads.find(run_number); load != kv_cache_loads.end()) {
		device_.cancel_storage_job(load->second.storage_job);
		kv_cache_loads.erase(load);
	}
}

void FakeCompute::end_run(uint32_t run_number)
{
	drop_kv_cache(run_number);
	WorkMeter::OutsideSection outside(device_.meter);
	heads.erase(run_number);
}

// A shard that the storage does not hold is not read, and the load fails. As on a real node, a load that a later one
// replaces is given up and not answered.
void FakeCompute::load_shard(int loaded_shard, uint32_t epoch)
{
	WorkMeter::OutsideSection outside(device_.meter);
	for (const auto &[run_number, step] : steps)
		maybe_answer_dropped_step(step);
	kv_caches.clear();
	steps.clear();
	heads.clear();
	for (const auto &[run_number, load] : kv_cache_loads)
		device_.cancel_storage_job(load.storage_job);
	kv_cache_loads.clear();
	weights = Weights::loading;
	shard = loaded_shard;
	load_epoch = epoch;
	load_number = ++serial_;
	device_.cancel_storage_job(load_storage_job);
	const int stage = env_.layout.stage(shard);
	are_tables_loaded = storage_.tables.count(stage) > 0;
	const bool is_stored = storage_.shards.count(shard) > 0;
	const bool is_warm =
		env_.config.model.is_first_load_free && device_.incarnation == 1 && env_.queue.now < Time::from_s(1);
	const uint64_t bytes = env_.model.shape.stages[stage].weights_bytes;
	const uint64_t read_ns = is_stored && !is_warm ? device_.spec.storage.duration_ns(1, bytes) : 0;
	auto done = [this, number = load_number, loaded_shard, epoch] { on_load_end(number, loaded_shard, epoch); };
	if (read_ns)
		load_storage_job =
			device_.add_storage_job(load_priority, [read_ns] { return read_ns; }, std::move(done));
	else
		device_.call_after(Duration{}, std::move(done));
}

void FakeCompute::drop_load()
{
	WorkMeter::OutsideSection outside(device_.meter);
	load_number = ++serial_;
	device_.cancel_storage_job(load_storage_job);
	// The load may have ended, with its answer still on the way.
	if (weights == Weights::loading)
		weights = Weights::none;
}

void FakeCompute::on_load_end(uint64_t number, int loaded_shard, uint32_t epoch)
{
	if (load_number != number)
		return;
	const bool has_weights = storage_.shards.count(loaded_shard) > 0;
	weights = has_weights ? Weights::loaded : Weights::none;
	schedule();
	device_.give_compute_answer_later([this, epoch, has_weights](Node &node) {
		node.input(device_.local_time(), ShardLoaded(epoch, has_weights));
	});
}

// ---- snapshots of its KV caches

uint64_t FakeCompute::copy_ns(uint64_t bytes) const
{
	return static_cast<uint64_t>(2 * static_cast<double>(bytes) / env_.config.model.snapshot_copy_gb_s);
}

void FakeCompute::save_kv_cache(uint32_t run_number, const ValueName &snapshot, uint64_t bytes)
{
	WorkMeter::OutsideSection outside(device_.meter);
	const auto kv_cache = kv_caches.find(run_number);
	if (kv_cache == kv_caches.end() || steps.count(run_number)) {
		env_.record.record_failed_check(device_.name(),
			std::format("the snapshot {} asked of the compute side {}", snapshot.str(),
				steps.count(run_number) ? "while a step is being computed" : "without a KV cache"));
		return;
	}
	if (is_saving_snapshot)
		return;
	is_saving_snapshot = true;
	const FakeStorage::FakeSnapshot saved{
		.bytes = bytes, .position_count = kv_cache->second.position_count, .hash = kv_cache->second.hash
	};
	copy_ns_due += copy_ns(bytes);
	device_.add_storage_job(Priority::extra_copy,
		[this, bytes] { return device_.spec.storage.duration_ns(1, bytes); }, [this, snapshot, saved] {
		is_saving_snapshot = false;
		storage_.snapshots[snapshot] = saved;
		device_.give_compute_answer_later([this, snapshot, bytes = saved.bytes](Node &node) {
			node.input(device_.local_time(), SnapshotSaved(snapshot, bytes));
		});
	});
}

void FakeCompute::load_kv_cache(const RunId &run, uint32_t kv_cache_version, const ValueName &snapshot)
{
	WorkMeter::OutsideSection outside(device_.meter);
	if (weights != Weights::loaded || steps.count(run.number))
		env_.record.record_failed_check(device_.name(),
			std::format("the snapshot {} to be loaded {}", snapshot.str(),
				steps.count(run.number) ? "while a step is being computed"
							: "without its shard loaded"));
	const Ticket ticket{ .load_epoch = load_epoch,
		.run_number = run.number,
		.kv_cache_version = kv_cache_version,
		.step = snapshot.step };
	const uint64_t number = ++serial_;
	const auto read_ns = [this, snapshot] {
		const auto held = storage_.snapshots.find(snapshot);
		return device_.spec.storage.duration_ns(1, held != storage_.snapshots.end() ? held->second.bytes : 0);
	};
	const uint64_t storage_job = device_.add_storage_job(Priority::background, read_ns,
		[this, run, ticket, snapshot, number] { on_kv_cache_read(run, ticket, snapshot, number); });
	kv_cache_loads[run.number] = KvCacheLoad{ number, storage_job };
}

void FakeCompute::on_kv_cache_read(const RunId &run, const Ticket &ticket, const ValueName &snapshot, uint64_t number)
{
	const auto load = kv_cache_loads.find(run.number);
	// The KV cache was dropped during the read's last turn, or the shard loaded again.
	if (load == kv_cache_loads.end() || load->second.number != number)
		return;
	kv_cache_loads.erase(load);
	const auto held = storage_.snapshots.find(snapshot);
	const bool ok = held != storage_.snapshots.end() && snapshot.shard() == shard;
	if (ok) {
		kv_caches[run.number] = FakeKvCache{
			.position_count = held->second.position_count, .hash = held->second.hash, .request = run.request
		};
		copy_ns_due += copy_ns(held->second.bytes);
		check_kv_cache(env_.number_in_run(run.request), snapshot.step, held->second.hash);
	}
	device_.give_compute_answer_later([this, ticket, snapshot, ok](Node &node) {
		node.input(device_.local_time(), KvCacheLoaded(ticket, snapshot, ok));
	});
}

// ---- the core

void FakeCompute::schedule()
{
	give_cpu();
	write_core_event();
}

// The event `core` says that the core turns to another step (-1: to none).
void FakeCompute::write_core_event()
{
	const int32_t at = stretch ? stretch->step : no_step;
	if (at == last_reported_step)
		return;
	last_reported_step = at;
	env_.record.write_event(device_.name(), common::Line("core").put("step", at == no_step ? -1 : at));
}

// The step being computed loses the core to a ready one that goes before it.
void FakeCompute::give_cpu()
{
	if (!stretch)
		device_.core.end_low_work();
	if (weights == Weights::loading || is_hung)
		return;
	FakeStep *next = find_first_ready();
	if (!next)
		return;
	if (stretch) {
		FakeStep *current = find_computing(*stretch);
		// A step that was dropped meanwhile keeps the core to the end of its stretch.
		if (!current || !goes_before(*next, *current))
			return;
		interrupt(*current);
	}
	begin_stretch(*next);
}

FakeCompute::FakeStep *FakeCompute::find_first_ready()
{
	FakeStep *first = nullptr;
	for (auto *jobs : { &heads, &steps })
		for (auto &[run_number, step] : *jobs)
			if (step.is_ready && (!first || goes_before(step, *first)))
				first = &step;
	return first;
}

FakeCompute::FakeStep *FakeCompute::find_computing(const Stretch &of_step)
{
	for (auto *jobs : { &heads, &steps }) {
		const auto job = jobs->find(of_step.run);
		if (job != jobs->end() && job->second.number == of_step.step_number)
			return &job->second;
	}
	return nullptr;
}

void FakeCompute::interrupt(FakeStep &step)
{
	const uint64_t computed =
		std::min(stretch->duration_ns, device_.core.idle_ns(stretch->since.ns(), env_.queue.now.ns()));
	step.remaining_ns = stretch->duration_ns - computed;
	step.is_ready = true;
	stretch.reset();
}

void FakeCompute::begin_stretch(FakeStep &step)
{
	if (!step.has_begun && !step.is_head_job)
		begin(step);
	step.is_ready = false;
	const Stretch begun{ .number = ++serial_,
		.run = step.job.run.number,
		.step_number = step.number,
		.step = step.job.step,
		.since = env_.queue.now,
		.duration_ns = stretch_ns(step) + std::exchange(copy_ns_due, 0) };
	stretch = begun;
	step.remaining_ns.reset();
	device_.core.begin_low_work(begun.since.ns());
	end_stretch_at(Time::from_ns(device_.core.low_work_ends_at(begun.since.ns(), begun.duration_ns)));
}

uint64_t FakeCompute::stretch_ns(const FakeStep &step) const
{
	if (step.remaining_ns)
		return *step.remaining_ns;
	const device::DeviceSlowdown device_slowdown =
		env_.devices.slowdown_of(env_.devices.kind_or_nominal(device_.id));
	if (step.is_head_job || step.part == FakeStep::Part::head_rows)
		return static_cast<uint64_t>(env_.config.model.head_ms * 1e6 * device_slowdown.read_ratio);
	const int stage = env_.layout.stage(shard);
	const double stretch_of_step = env_.model.compute_stretch_ns(stage, step.job.token_count, device_slowdown);
	const bool is_at_handoff =
		env_.model.has_handoff(stage) && step.allreduces_done == env_.model.stage_allreduce_count(stage);
	if (!is_at_handoff)
		return static_cast<uint64_t>(stretch_of_step);
	// The last two stretches are divided at the stage's output instead (go_on).
	const double after_output_ns = env_.model.after_output_ns(stage, step.job.token_count, device_slowdown);
	return static_cast<uint64_t>(step.part == FakeStep::Part::handoff_partial_sum
			? after_output_ns
			: 2 * stretch_of_step - after_output_ns);
}

// The stretch is done then, unless the core is given high-priority work meanwhile.
void FakeCompute::end_stretch_at(Time at)
{
	device_.call_after(at - env_.queue.now, [this, number = stretch->number] { on_stretch_end(number); });
}

void FakeCompute::on_stretch_end(uint64_t of_stretch)
{
	if (!stretch || stretch->number != of_stretch)
		return;
	const Time ends_at = Time::from_ns(device_.core.low_work_ends_at(stretch->since.ns(), stretch->duration_ns));
	if (ends_at > env_.queue.now) {
		end_stretch_at(ends_at);
		return;
	}
	const Stretch ended = *stretch;
	stretch.reset();
	FakeStep *step = find_computing(ended);
	if (step && step->is_head_job)
		finish_head(ended.run);
	else if (step)
		go_on(*step);
	schedule();
}

void FakeCompute::when_core_is_free(std::function<void()> &&callback)
{
	if (device_.is_core_free()) {
		device_.call_after(Duration{}, std::move(callback));
		return;
	}
	const Time now = env_.queue.now, free_at = device_.core_free_at();
	device_.call_after(free_at > now ? free_at - now : core_look_again_after,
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

// The step has no partial sum of its own there: an empty one tells the protocol that it waits.
void FakeCompute::wait_for_handoff(FakeStep &step)
{
	begin(step);
	step.wait = FakeStep::Wait{ .allreduce = handoff_allreduce };
	device_.give_compute_answer_later([this, ticket = ticket_of(step.job)](Node &node) {
		node.input(device_.local_time(), PartialSumComputed(ticket, handoff_allreduce, {}));
	});
}

void FakeCompute::make_ready_if_complete(FakeStep &step)
{
	if (step.is_reading_rows || step.wait)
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

// The last stage's layers are done. The head rows of every other shard need the head's input, so the protocol gets it
// before this shard computes its own.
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
		node.input(device_.local_time(), StageOutputComputed(ticket, std::move(head_input)));
	});
}

// The stage's output is given as soon as it is produced. The partial sum of the handoff is computed after that.
void FakeCompute::give_output(FakeStep &step)
{
	step.part = FakeStep::Part::handoff_partial_sum;
	step.is_ready = true;
	std::vector<char> output =
		make_value(hidden_state_hash(step.hash), env_.model.output_bytes(step.job.token_count));
	device_.give_compute_answer_later(
		[this, ticket = ticket_of(step.job), output = std::move(output)](Node &node) mutable {
		node.input(device_.local_time(), StageOutputComputed(ticket, std::move(output)));
	});
}

void FakeCompute::wait_at_allreduce(FakeStep &step)
{
	const int stage = env_.layout.stage(shard), allreduce = step.allreduces_done;
	FakeStep::Wait wait;
	std::vector<char> partial_sum;
	if (allreduce < env_.model.stage_allreduce_count(stage)) {
		const auto [own, added] =
			env_.model.shape.stages[stage].allreduces[allreduce].of_tokens(step.job.token_count);
		const uint64_t hash = partial_sum_hash(kv_caches[step.job.run.number].hash, step.hash, allreduce);
		wait.own_bytes = own;
		wait.allreduce = common::narrow<uint8_t>(allreduce);
		partial_sum = make_partial_sum(hash, own + added, own, env_.layout.P);
	} else {
		partial_sum = encode_argmax(best_row(head_input_digest(step)));
		wait.own_bytes = partial_sum.size();
		wait.allreduce = head_allreduce;
	}
	step.allreduces_done++;
	step.wait = wait;
	device_.give_compute_answer_later([this, ticket = ticket_of(step.job), allreduce = wait.allreduce,
						  partial_sum = std::move(partial_sum)](Node &node) mutable {
		node.input(device_.local_time(), PartialSumComputed(ticket, allreduce, std::move(partial_sum)));
	});
}

void FakeCompute::finish(uint32_t run_number)
{
	const FakeStep step = std::move(steps[run_number]);
	steps.erase(run_number);
	FakeKvCache &kv_cache = kv_caches[run_number];
	const int stage = env_.layout.stage(shard), token_count = step.job.token_count;
	const bool is_last_stage = env_.layout.is_last_stage(shard);
	std::vector<char> output, handoff;  // empty: none, or given already
	if (!is_last_stage && step.part != FakeStep::Part::handoff_partial_sum)
		output = make_value(hidden_state_hash(step.hash), env_.model.output_bytes(token_count));
	// From the KV cache as it was when the step began, like the step's other partial sums.
	if (env_.model.has_handoff(stage)) {
		const size_t size = env_.model.shape.stages[stage].handoff.of_tokens(token_count).added;
		handoff = make_partial_sum(
			partial_sum_hash(kv_cache.hash, step.hash, handoff_allreduce), size, 0, env_.layout.P);
	}
	kv_cache.hash = next_kv_cache_hash(kv_cache.hash, step.hash);
	kv_cache.position_count = step.job.first_position + token_count;
	const uint32_t request = env_.number_in_run(step.job.run.request);
	check_kv_cache(request, step.job.step, kv_cache.hash);
	StepResult result;
	if (is_last_stage && step.job.yields_token) {
		result.has_token = true;
		// With one shard the head has no all-reduce.
		result.token = env_.layout.S < 2 ? best_row(head_input_digest(step)).token : step.token;
	}
	const bool is_of_prompt = step.job.token_count > 1;
	(is_of_prompt ? counts.prompt_steps : counts.decode_steps)++;
	(is_of_prompt ? counts.prompt_tokens : counts.decode_tokens) += common::narrow<uint64_t>(step.job.token_count);
	device_.give_compute_answer_later([this, ticket = ticket_of(step.job), result, output = std::move(output),
						  handoff = std::move(handoff)](Node &node) mutable {
		if (!output.empty())
			node.input(device_.local_time(), StageOutputComputed(ticket, std::move(output)));
		if (!handoff.empty())
			node.input(device_.local_time(),
				PartialSumComputed(ticket, handoff_allreduce, std::move(handoff)));
		node.input(device_.local_time(), StepDone(ticket, result));
	});
}

void FakeCompute::check_kv_cache(uint32_t request, int32_t step, uint64_t hash)
{
	const auto reference = env_.references.find(request);
	if (reference == env_.references.end() || !reference->second.kv_cache_hashes.has(step))
		return;
	if (reference->second.kv_cache_hashes[step][shard] != hash)
		env_.record.record_failed_check(device_.name(),
			std::format("request {} step {} on shard {}: the KV cache is not the reference's", request,
				step, shard));
}

void FakeCompute::finish_head(uint32_t run_number)
{
	const FakeStep rows = std::move(heads[run_number]);
	heads.erase(run_number);
	std::vector<char> best = encode_argmax(best_row(digest(rows.job.hidden_state)));
	// Head rows belong to no KV cache.
	const Ticket ticket{
		.load_epoch = load_epoch, .run_number = run_number, .kv_cache_version = 0, .step = rows.job.step
	};
	device_.give_compute_answer_later([this, ticket, best = std::move(best)](Node &node) mutable {
		node.input(device_.local_time(), HeadPartialSumComputed(ticket, std::move(best)));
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

FakeCompute::FakeStep *FakeCompute::find_waiting(
	uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint8_t allreduce)
{
	const auto found = steps.find(run_number);
	if (found == steps.end())
		return nullptr;
	FakeStep &of_run = found->second;
	const bool is_this_step = of_run.job.kv_cache_version == kv_cache_version && of_run.job.step == step;
	return is_this_step && of_run.wait && of_run.wait->allreduce == allreduce ? &of_run : nullptr;
}

// The partial sums are checked even if no step waits. As on a real node they are added once the core is free, and the
// step goes on then. The protocol gets the sum before the step's next partial sum.
void FakeCompute::add(
	FakeStep *waiting, int32_t step, uint8_t allreduce, const std::vector<std::vector<char>> &partial_sums)
{
	const std::expected<std::vector<char>, std::string> sum =
		sum_of(partial_sums, allreduce, waiting ? waiting->wait->own_bytes : 0);
	if (!sum) {
		const uint32_t request = waiting ? env_.number_in_run(waiting->job.run.request) : 0;
		const std::string &why = sum.error();
		env_.record.record_failed_check(device_.name(),
			std::format("request {} step {} all-reduce {}: the partial sums given cannot be added, their "
				    "sizes are {}{}{}",
				request, step, allreduce, describe_sizes(partial_sums), why.empty() ? "" : ": ", why));
		return;
	}
	if (!waiting)
		return;
	when_core_is_free([this, ticket = ticket_of(waiting->job), allreduce, sum = *sum]() mutable {
		// The step may have been dropped meanwhile.
		FakeStep *still_waiting =
			find_waiting(ticket.run_number, ticket.kv_cache_version, ticket.step, allreduce);
		if (!still_waiting)
			return;
		take_sum(*still_waiting, sum);
		give_sum(ticket, allreduce, std::move(sum));
	});
}

std::expected<std::vector<char>, std::string> FakeCompute::sum_of(
	const std::vector<std::vector<char>> &partial_sums, uint8_t allreduce, size_t own_bytes) const
{
	if (partial_sums.empty())
		return std::unexpected("");
	if (allreduce == head_allreduce)
		return best_argmax(partial_sums);
	if (!are_of_one_size(partial_sums))
		return std::unexpected("");
	const size_t size = partial_sums[0].size();
	const auto add_all = [this](char *out, const std::vector<const char *> &added_bytes, size_t added) {
		sum_by_slices(out, added_bytes, added, env_.layout.P);
	};
	std::expected<std::vector<char>, std::string> sum =
		sum_partial_sums_with(partial_sums, size - std::min(own_bytes, size), add_all);
	if (sum && sum->size() < 8)
		sum->resize(8);
	return sum;
}

void FakeCompute::take_sum(FakeStep &waiting, const std::vector<char> &sum)
{
	if (sum.size() < 8)
		return;
	const FakeStep::Wait ended = *std::exchange(waiting.wait, std::nullopt);
	// The handoff's sum too: it goes in before the step's first stretch.
	if (ended.allreduce != head_allreduce) {
		waiting.hash = mix64(waiting.hash, digest_of_sum(sum, ended.own_bytes, env_.layout.P));
		make_ready_if_complete(waiting);
		return;
	}
	memcpy(&waiting.token, sum.data(), 4);
	device_.call_after(Duration{}, [this, run_number = waiting.job.run.number, step_number = waiting.number] {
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

void FakeCompute::give_sum(const Ticket &ticket, uint8_t allreduce, std::vector<char> &&sum)
{
	device_.give_answer([this, ticket, allreduce, sum = std::move(sum)]() mutable {
		device_.node->input(device_.local_time(), SumComputed(ticket, allreduce, std::move(sum)));
	});
}

// A step that the protocol no longer wants still answers now and then, as a real compute side finishes what it began.
void FakeCompute::maybe_answer_dropped_step(const FakeStep &step)
{
	const double probability = env_.config.bugs.dropped_step_answer_probability;
	if (probability <= 0 || !step.has_begun || device_.callback_random.uniform() >= probability)
		return;
	counts.dropped_step_answer_count++;
	const Duration delay = Duration::from_ns(
		static_cast<uint64_t>(env_.config.model.step_ms * 1e6 * device_.callback_random.uniform()));
	const uint64_t wrong = step.hash ^ 0x5a5a5a5a5a5a5a5aULL;
	device_.call_after(delay,
		[this, ticket = ticket_of(step.job), allreduce = step.allreduces_done,
			token_count = step.job.token_count, yields_token = step.job.yields_token, wrong] {
		device_.give_answer([this, ticket, allreduce, token_count, yields_token, wrong] {
			answer_dropped_step(ticket, allreduce, token_count, yields_token, wrong);
		});
	});
}

// The step's partial sum there, its output and its end, made for the shard that the node is on by then.
void FakeCompute::answer_dropped_step(
	const Ticket &ticket, int allreduce, int token_count, bool yields_token, uint64_t running_hash)
{
	Node &node = *device_.node;
	const int stage = env_.layout.stage(shard);
	if (allreduce < env_.model.stage_allreduce_count(stage)) {
		const auto [own, added] = env_.model.shape.stages[stage].allreduces[allreduce].of_tokens(token_count);
		node.input(device_.local_time(),
			PartialSumComputed(
				ticket, common::narrow<uint8_t>(allreduce), make_value(running_hash, own + added)));
	}
	StepResult result;
	if (!env_.layout.is_last_stage(shard)) {
		const size_t size = env_.model.output_bytes(token_count);
		node.input(device_.local_time(),
			StageOutputComputed(ticket, make_value(hidden_state_hash(running_hash), size)));
	} else if (yields_token) {
		result.has_token = true;
		result.token = below(running_hash, env_.config.model.vocab_size);
	}
	node.input(device_.local_time(), StepDone(ticket, result));
}

// ---- broken on purpose

void FakeCompute::corrupt_kv_caches()
{
	for (auto &[run_number, kv_cache] : kv_caches)
		kv_cache.hash ^= 1;
}

}  // namespace simulator
