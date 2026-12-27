// Replay: what a lane's run takes from its own logs instead of from other nodes. Backfill: which values the stage's log
// lacks, and from which step on, to be taken from the stage's other nodes.
#include "protocol/serving/lane.h"

#include <algorithm>
#include <cstdint>

namespace protocol {

// ---- replay

bool Lane::can_replay(const ValueName &name) const
{
	if (!is_on_shard() || !is_within_fetch_ahead(name.step))
		return false;
	const bool is_step_input = name.kind == ValueKind::table_rows || Graph::is_shared_input(name, stage());
	return is_step_input && is_logged(env_.layout, hosted_shard_.current_shard(), name) &&
		logs_.find_log_with(name) != nullptr;
}

void Lane::store_logged_value(const ValueName &name, const std::vector<char> &bytes)
{
	if (loaded_request() && request_id_ == name.request && can_replay(name) && !find_value(name))
		store_value(name, std::vector<char>(bytes));
}

// ---- steps the storage has not written yet

int Lane::count_unwritten_steps(int32_t own_log_before) const
{
	const LogId own_log = own_log_id();
	int steps = 0;
	for (const auto &[id, log] : logs_.all())
		steps += log.count_unwritten_steps(id == own_log ? own_log_before : INT32_MAX);
	return steps;
}

// ---- backfill

// Table rows are left out, because no record says that a log holds them (Graph::holds): each step asks a node that
// stores the tables. Tokens are left out, because no stage's log records them.
std::vector<ValueName> Lane::shared_log_values(const StepInputsOutputs &inputs_outputs) const
{
	std::vector<ValueName> names;
	const int own_stage = stage();
	if (inputs_outputs.input && Graph::is_shared_input(*inputs_outputs.input, own_stage))
		names.push_back(*inputs_outputs.input);
	for (const Allreduce &allreduce : inputs_outputs.allreduces)
		if (Graph::is_shared_input(allreduce.sum, own_stage))
			names.push_back(allreduce.sum);
	return names;
}

int32_t Lane::first_incomplete_step() const
{
	int32_t step = run_->backfill_start_.stage == stage() ? run_->backfill_start_.first_step : 0;
	const auto is_written = [&](const ValueName &name) {
		const Log *log = logs_.find_log_with(name);
		return log && !log->is_unwritten(name);
	};
	for (; step < loaded_request()->steps.step_count(); step++) {
		const std::vector<ValueName> names = shared_log_values(step_inputs_outputs(step));
		if (!std::all_of(names.begin(), names.end(), is_written))
			break;
	}
	return step;
}

int32_t Lane::last_fetch_ahead_step() const
{
	return hosted_shard_.is_loaded() && run_->kv_cache.last_step != no_step
		? run_->kv_cache.last_step + fetch_ahead_steps
		: before_first_step;
}

bool Lane::should_backfill(int32_t peers_logged_through) const
{
	return is_on_shard() && loaded_request() && peers_logged_through > last_fetch_ahead_step();
}

void Lane::record_backfill_start(int32_t peers_logged_through)
{
	if (should_backfill(peers_logged_through))
		run_->backfill_start_ = RequestRun::BackfillStart{ stage(), first_incomplete_step() };
}

// Returns nothing while the other nodes' logs go no further than the steps this node asks for anyway.
std::vector<ValueName> Lane::log_values_to_fetch(int32_t peers_logged_through, int max_steps) const
{
	std::vector<ValueName> names;
	if (!should_backfill(peers_logged_through))
		return names;
	const int32_t first_step = first_incomplete_step();
	const int step_room = max_steps - count_unwritten_steps(0);
	const int32_t last_step = std::min(
		{ peers_logged_through, loaded_request()->steps.step_count() - 1, first_step + step_room - 1 });
	for (int32_t step = std::max(first_step, last_fetch_ahead_step() + 1); step <= last_step; step++)
		for (const ValueName &name : shared_log_values(step_inputs_outputs(step)))
			if (!logs_.find_log_with(name))
				names.push_back(name);
	return names;
}

std::vector<ValueName> Lane::values_to_read() const
{
	std::vector<ValueName> names;
	const auto add_if_unread = [&](const ValueName &name) {
		if (can_replay(name) && !find_value(name) && !logs_.is_reading(name))
			names.push_back(name);
	};
	for (int32_t step = run_->kv_cache.last_step + 1;
		step <= run_->kv_cache.last_step + fetch_ahead_steps && step < loaded_request()->steps.step_count();
		step++) {
		const StepInputsOutputs &inputs_outputs = step_inputs_outputs(step);
		for (const std::optional<ValueName> &name : { inputs_outputs.input, inputs_outputs.table_rows })
			if (name)
				add_if_unread(*name);
		for (const Allreduce &allreduce : inputs_outputs.allreduces)
			add_if_unread(allreduce.sum);
	}
	return names;
}

// Scans only when the KV cache is a new one or has moved on. Only then can a log hold a value that is missing in
// memory: store_value puts a value in both, the values of the next steps are not dropped (Graph::belongs_in_memory),
// and a value read for another node is stored here as well (store_logged_value).
bool Lane::start_log_reads()
{
	KvCacheState &kv_cache = run_->kv_cache;
	if (kv_cache.log_read_key.matches(kv_cache.last_step)) {
		verify_.check([&] { return values_to_read().empty(); },
			"a log holds a value that a next step takes, and it is neither in memory nor being read");
		return false;
	}
	kv_cache.log_read_key.set(kv_cache.last_step);
	const std::vector<ValueName> names = values_to_read();
	for (const ValueName &name : names)
		logs_.start_read(name, /*is_for_step=*/true, storage_);
	return !names.empty();
}

}  // namespace protocol
