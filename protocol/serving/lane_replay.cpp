// Replay: what a lane's run takes from the node's own logs instead of from other nodes. Backfill: what the stage's log
// lacks and other nodes' logs have.
#include "protocol/serving/lane.h"

#include <algorithm>
#include <cstdint>

namespace protocol {

// ---- replay

bool RequestRun::can_replay(const ValueName &name) const
{
	if (!is_on_shard() || !is_within_fetch_ahead(name.step))
		return false;
	const bool is_step_input = name.kind == ValueKind::table_rows || Graph::is_shared_input(name, stage());
	return is_step_input && is_logged(env_.layout, hosted_shard_.current_shard(), name) &&
		logs_.find_log_with(name) != nullptr;
}

void RequestRun::put_logged_value(const ValueName &name, const std::vector<char> &bytes)
{
	const bool is_of_run = loaded_request() && id_.request == name.request;
	if (is_of_run && can_replay(name) && !find_value(name))
		put_value(name, std::vector<char>(bytes));
}

// ---- steps the storage has not written yet

bool RequestRun::is_storage_behind(int32_t step) const
{
	const LogId own_log = own_log_id();
	size_t steps = 0;
	for (const auto &[id, log] : logs_.all()) {
		std::set<int32_t> unwritten = log.unwritten_steps(LoggedFor::step);
		if (id == own_log)
			unwritten.erase(unwritten.lower_bound(step), unwritten.end());
		steps += unwritten.size();
	}
	return steps >= max_unwritten_steps;
}

std::set<int32_t> RequestRun::unwritten_steps_of_own_log() const
{
	const Log *own_log = logs_.find(own_log_id());
	return own_log ? own_log->unwritten_steps() : std::set<int32_t>{};
}

int RequestRun::count_unwritten_steps_of_other_logs() const
{
	return logs_.count_unwritten_steps() - common::narrow<int>(unwritten_steps_of_own_log().size());
}

bool RequestRun::waits_for_storage(bool is_behind)
{
	if (is_behind && !kv_cache_.is_blocked_by_storage)
		storage_blocked_count_++;
	kv_cache_.is_blocked_by_storage = is_behind;
	return is_behind;
}

// ---- backfill

std::vector<ValueName> RequestRun::values_to_backfill(int32_t step, int32_t target) const
{
	std::vector<ValueName> names = Graph::shared_log_values(step_inputs_outputs(step), stage());
	if (step > target)
		std::erase_if(names, [&](const ValueName &name) { return !Graph::is_shared_input(name, stage()); });
	return names;
}

int32_t RequestRun::first_incomplete_step() const
{
	const int32_t target = install_target();
	const bool is_start_noted = backfill_start_.stage == stage() && backfill_start_.install_target == target;
	const auto is_written = [&](const ValueName &name) {
		const Log *log = logs_.find_log_with(name);
		return log && !log->is_unwritten(name);
	};
	const auto first_incomplete_from = [&](int32_t step) {
		for (; step < loaded_request()->steps.step_count(); step++) {
			const std::vector<ValueName> names = values_to_backfill(step, target);
			if (!std::all_of(names.begin(), names.end(), is_written))
				break;
		}
		return step;
	};
	const int32_t step = first_incomplete_from(is_start_noted ? backfill_start_.first_step : 0);
	verify_.check([&] { return first_incomplete_from(0) == step; },
		"the first step that a log lacks is another than from the start that was noted");
	backfill_start_ = BackfillStart{ stage(), step, target };
	return step;
}

int32_t RequestRun::last_fetch_ahead_step() const
{
	return hosted_shard_.is_loaded() && kv_cache_.last_step != no_step ? kv_cache_.last_step + fetch_ahead_steps
									   : before_first_step;
}

int32_t RequestRun::other_stage_logged_through(int32_t stage) const
{
	return logs_.shared_values_through(LogId{ request(), stage }, shared_log_names(stage), verify_);
}

LoggedNamesByStep RequestRun::shared_log_names(int32_t stage) const
{
	const int32_t shard = env_.layout.shard(stage, 0);
	return { .key = { .shard = shard }, .names = [this, stage, shard](int32_t step) {
		const RequestSteps &steps = loaded_request()->steps;
		return step < steps.step_count()
			? LoggedNamesByStep::Names(Graph::shared_log_values(
				  env_.graph.step_inputs_outputs(request(), steps, shard, env_.id, {}, step), stage))
			: std::nullopt;
	} };
}

bool RequestRun::should_backfill(int32_t peers_logged_through) const
{
	return is_on_shard() && loaded_request() && peers_logged_through > last_fetch_ahead_step();
}

std::vector<ValueName> RequestRun::log_values_to_fetch(
	int32_t peers_logged_through, int max_steps, bool is_waited_for) const
{
	const bool may_backfill =
		is_waited_for ? is_on_shard() && loaded_request() : should_backfill(peers_logged_through);
	if (!may_backfill)
		return {};
	const std::set<int32_t> own_steps = unwritten_steps_of_own_log();
	// How many steps are in memory: these, those gone over below, and the unwritten later ones of its own log.
	int steps = count_unwritten_steps_of_other_logs();
	const int32_t first_step = first_incomplete_step(), last_step = last_logged_step(peers_logged_through);
	int32_t end_step = first_step;
	for (; end_step <= last_step; end_step++) {
		const auto later_steps = std::distance(own_steps.upper_bound(end_step), own_steps.end());
		if (++steps + common::narrow<int>(later_steps) > max_steps)
			break;
	}
	return log_values_lacking(first_step, end_step, is_waited_for ? before_first_step : last_fetch_ahead_step());
}

bool RequestRun::lacks_log_values(int32_t peers_logged_through, int max_steps) const
{
	if (!should_backfill(peers_logged_through))
		return false;
	const int32_t first_step = first_incomplete_step(), end_step = first_step + max_steps;
	const int32_t last_step = last_logged_step(peers_logged_through);
	return end_step <= last_step || !log_values_lacking(first_step, last_step + 1, last_fetch_ahead_step()).empty();
}

int32_t RequestRun::last_logged_step(int32_t peers_logged_through) const
{
	return std::min(peers_logged_through, loaded_request()->steps.step_count() - 1);
}

std::vector<ValueName> RequestRun::log_values_lacking(
	int32_t first_step, int32_t end_step, int32_t asked_anyway_through) const
{
	std::vector<ValueName> names;
	const int32_t target = install_target();
	for (int32_t step = first_step; step < end_step; step++) {
		// Of a step whose inputs the run asks for anyway, only the output is left to backfill.
		const bool is_asked_anyway = step <= asked_anyway_through;
		for (const ValueName &name : values_to_backfill(step, target)) {
			const bool is_own_output = name.kind == ValueKind::stage_output && name.stage() == stage();
			if ((!is_asked_anyway || is_own_output) && !logs_.find_log_with(name))
				names.push_back(name);
		}
	}
	return names;
}

std::vector<ValueName> RequestRun::values_to_read() const
{
	std::vector<ValueName> names;
	const auto add_if_unread = [&](const ValueName &name) {
		if (can_replay(name) && !find_value(name) && !logs_.is_reading(name, Priority::step))
			names.push_back(name);
	};
	for (int32_t step = kv_cache_.last_step + 1;
		step <= kv_cache_.last_step + fetch_ahead_steps && step < loaded_request()->steps.step_count();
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

// Looks only when the KV cache is a new one or has moved on. Only then can a log hold a value that a next step takes
// and that is not in memory: put_value puts a value in both, the values of the next steps are not dropped
// (Graph::belongs_in_memory), and a value read for another node is stored here as well (put_logged_value).
bool RequestRun::start_log_reads()
{
	if (kv_cache_.log_read_key.matches(kv_cache_.last_step)) {
		verify_.check([&] { return values_to_read().empty(); },
			"a log holds a value that a next step takes, and it is neither in memory nor being read");
		return false;
	}
	kv_cache_.log_read_key.set(kv_cache_.last_step);
	const std::vector<ValueName> names = values_to_read();
	for (const ValueName &name : names)
		logs_.start_read(name, Priority::step, storage_);
	return !names.empty();
}

}  // namespace protocol
