#include "protocol/serving/run_inputs.h"

#include <algorithm>

namespace protocol {

// Invariant: everything read here is in RunInputsKey, except what step_inputs_outputs depends on besides
// (RequestRun::StepCacheKey).
std::vector<RunInput> list_run_inputs(const Lane &lane, const HostedShard &hosted_shard)
{
	using Kind = RunInput::Kind;
	const RequestHeaders::LoadedRequest *request = lane.loaded_request();
	if (!request)
		return { RunInput{ .kind = Kind::request } };
	// the inputs of the on-demand values
	std::vector<RunInput> inputs{ RunInput{ .kind = Kind::on_demand_inputs } };
	const KvCacheState &kv_cache = lane.run()->kv_cache;
	if (!hosted_shard.is_loaded() || kv_cache.last_step == no_step)
		return inputs;
	// The current step's all-reduces, all of them at once: a node provides its partial sum as soon as it is made,
	// and the handoff was on its way before the step began. Only the one the step waits at blocks it. They are
	// asked for even if every other node is far past this step: then the values are in those nodes' logs.
	if (kv_cache.step)
		for (const Allreduce &allreduce : kv_cache.step->inputs_outputs.allreduces) {
			const bool is_waited_for = kv_cache.step->waiting_allreduce == (int)allreduce.number;
			const BlockedSince blocked_since =
				is_waited_for ? BlockedSince::compute_stopped : BlockedSince::not_blocking;
			inputs.push_back(RunInput{ .kind = Kind::allreduce,
				.step = kv_cache.step->step,
				.allreduce = allreduce,
				.blocked_since = blocked_since });
		}
	// The all-reduces of the node's own stage are asked for one step ahead: those of the next step, once the
	// current step has all its sums or while there is no current step. If they were asked for only when the step
	// begins, one lost ask would hold the step up. The head's all-reduce is not asked for ahead: its partial sums
	// are made on demand, once the step has ended.
	int32_t early_step = no_step;
	if (!kv_cache.step)
		early_step = kv_cache.last_step + 1;
	else if (has_all_stage_sums(lane))
		early_step = kv_cache.step->step + 1;
	// What the next steps take from the stage before: the input and the handoff; and the table rows. While there is
	// no current step, the run is stopped for the input and the table rows of the first of these steps.
	for (int32_t step = kv_cache.last_step + 1;
		step <= kv_cache.last_step + fetch_ahead_steps && step < request->steps.step_count(); step++) {
		if (kv_cache.step && kv_cache.step->step >= step)
			continue;
		const StepInputsOutputs &inputs_outputs = lane.step_inputs_outputs(step);
		const bool is_stopped_for = !kv_cache.step && step == kv_cache.last_step + 1;
		const BlockedSince blocked_since =
			is_stopped_for ? BlockedSince::compute_stopped : BlockedSince::not_blocking;
		if (inputs_outputs.input)
			inputs.push_back(RunInput{
				.kind = Kind::value, .name = *inputs_outputs.input, .blocked_since = blocked_since });
		for (const Allreduce &allreduce : inputs_outputs.allreduces) {
			const bool is_asked_early = step == early_step && allreduce.number != head_allreduce;
			if (allreduce.partial_sum_stage != lane.stage() || is_asked_early)
				inputs.push_back(RunInput{ .kind = Kind::allreduce,
					.step = step,
					.allreduce = allreduce,
					.blocked_since = BlockedSince::not_blocking });
		}
		if (inputs_outputs.table_rows)
			inputs.push_back(RunInput{ .kind = Kind::value,
				.name = *inputs_outputs.table_rows,
				.blocked_since = blocked_since });
	}
	return inputs;
}

RunInputsKey make_run_inputs_key(const Lane &lane, const HostedShard &hosted_shard)
{
	const KvCacheState &kv_cache = lane.run()->kv_cache;
	RunInputsKey key;
	key.has_request = lane.loaded_request() != nullptr;
	key.shard = hosted_shard.current_shard();
	key.loaded_shard = hosted_shard.loaded_shard();
	key.request_id = lane.request();
	key.kv_cache_step = kv_cache.last_step;
	if (kv_cache.step) {
		key.computing_step = kv_cache.step->step;
		key.waiting_allreduce = kv_cache.step->waiting_allreduce;
	}
	key.has_all_stage_sums = has_all_stage_sums(lane);
	return key;
}

bool has_all_stage_sums(const Lane &lane)
{
	const KvCacheState &kv_cache = lane.run()->kv_cache;
	if (!kv_cache.step)
		return false;
	const std::vector<Allreduce> &allreduces = kv_cache.step->inputs_outputs.allreduces;
	return std::all_of(allreduces.begin(), allreduces.end(), [&](const Allreduce &allreduce) {
		const bool is_of_own_stage =
			allreduce.partial_sum_stage == lane.stage() && allreduce.number != head_allreduce;
		return !is_of_own_stage || lane.find_value(allreduce.sum);
	});
}

// ---- the state of an all-reduce

namespace {

// the shard's own partial sum of the all-reduce
ValueName partial_sum_of(const Allreduce &allreduce, int32_t shard)
{
	return partial_sum_name(allreduce.sum.request, shard, allreduce.number, allreduce.sum.step);
}

}  // namespace

AllreduceState make_allreduce_state(const Lane &lane, int32_t shard, const Allreduce &allreduce)
{
	const Layout &layout = lane.env().layout;
	AllreduceState state;
	state.is_done = lane.has_locally(allreduce.sum);
	if (state.is_done)
		return state;
	const auto look_up = [&](const ValueName &name) {
		return AllreduceState::AllreduceValue{ .name = name, .is_held = lane.has_locally(name) };
	};
	const int rank = layout.rank(shard);
	const auto look_up_own_slice = [&](const ValueName &whole) {
		return look_up(allreduce.is_sliced ? slice_name(whole, rank) : whole);
	};

	state.sum = look_up_own_slice(allreduce.sum);
	for (const ValueName &partial_sum : allreduce.gathered_partial_sums)
		state.partial_sums.push_back(look_up_own_slice(partial_sum));
	state.gathered_count = (uint32_t)state.partial_sums.size();
	state.has_own_partial_sum = state.gathered_count > 0 && lane.has_locally(partial_sum_of(allreduce, shard));
	for (const ValueName &partial_sum : allreduce.partial_sums)
		if (partial_sum.stage_or_shard != shard)
			state.partial_sums.push_back(look_up_own_slice(partial_sum));
	for (uint32_t position = 0; position < state.partial_sums.size(); position++)
		state.positions_by_shard.emplace_back(state.partial_sums[position].name.stage_or_shard, position);
	std::sort(state.positions_by_shard.begin(), state.positions_by_shard.end());
	if (allreduce.is_sliced)
		for (const ValueName &partial_sum : allreduce.partial_sums)
			if (const int other_rank = layout.rank(partial_sum.stage_or_shard); other_rank != rank)
				state.slices.push_back(look_up(slice_name(allreduce.sum, other_rank)));
	return state;
}

AllreduceChange update_allreduce_state(
	const Lane &lane, int32_t shard, const Allreduce &allreduce, AllreduceState &state, const ValueName &name)
{
	const AllreduceChange all_positions{ .is_all = true, .positions = {} };
	if (name.kind == ValueKind::sum) {
		const bool is_done = lane.has_locally(allreduce.sum);
		if (is_done && !state.is_done) {
			state.is_done = true;
			return all_positions;
		}
		if (!is_done && state.is_done) {
			state = make_allreduce_state(lane, shard, allreduce);
			return all_positions;
		}
	}
	AllreduceChange change;
	if (state.is_done)
		return change;
	const auto update_value = [&](AllreduceState::AllreduceValue &value, size_t position) {
		const bool is_held = lane.has_locally(value.name);
		if (is_held != value.is_held)
			change.positions.push_back(position);
		value.is_held = is_held;
	};
	if (name.kind == ValueKind::sum) {
		update_value(state.sum, state.sum_position());
		for (size_t index = 0; index < state.slices.size(); index++)
			if (name.slice < 0 || state.slices[index].name.slice == name.slice)
				update_value(state.slices[index], state.slice_position(index));
		return change;
	}
	if (state.gathered_count > 0 && name.stage_or_shard == shard) {
		const bool has_own_partial_sum = lane.has_locally(partial_sum_of(allreduce, shard));
		if (has_own_partial_sum != state.has_own_partial_sum)
			for (size_t position = 0; position < state.gathered_count; position++)
				change.positions.push_back(position);
		state.has_own_partial_sum = has_own_partial_sum;
	}
	auto it = std::lower_bound(
		state.positions_by_shard.begin(), state.positions_by_shard.end(), std::pair{ name.stage_or_shard, 0u });
	for (; it != state.positions_by_shard.end() && it->first == name.stage_or_shard; ++it)
		update_value(state.partial_sums[it->second], it->second);
	return change;
}

}  // namespace protocol
