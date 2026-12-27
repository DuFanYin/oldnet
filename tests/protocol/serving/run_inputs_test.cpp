// Tests of what a lane's run is missing: list_run_inputs, its key, and AllreduceState.
#include <algorithm>

#include "protocol/serving/run_inputs.h"
#include "tests/check.h"
#include "tests/protocol/serving/lane_fixture.h"

using namespace protocol;
using lane_fixture::OneLane;
using Kind = RunInput::Kind;

namespace {

std::vector<Kind> kinds(const std::vector<RunInput> &inputs)
{
	std::vector<Kind> kinds;
	for (const RunInput &run_input : inputs)
		kinds.push_back(run_input.kind);
	return kinds;
}

}  // namespace

// Until the request itself is here, it is the only input the run lacks. After that, the inputs of the on-demand values
// come first. Nothing is missing for a step while the node is on no shard, its weights are not loaded, or it has no KV
// cache.
TEST(run_inputs_without_a_kv_cache_are_of_no_step)
{
	OneLane fixture(1);
	fixture.begin_request();
	CHECK(kinds(list_run_inputs(fixture.lane, fixture.hosted_shard)) == std::vector<Kind>{ Kind::request });
	fixture.store_request();
	// the weights are not loaded
	CHECK(kinds(list_run_inputs(fixture.lane, fixture.hosted_shard)) ==
		std::vector<Kind>{ Kind::on_demand_inputs });
	fixture.load_weights();
	// there is no KV cache
	CHECK(kinds(list_run_inputs(fixture.lane, fixture.hosted_shard)) ==
		std::vector<Kind>{ Kind::on_demand_inputs });
	fixture.hosted_shard.move_to_shard(-1);
	CHECK(kinds(list_run_inputs(fixture.lane, fixture.hosted_shard)) ==
		std::vector<Kind>{ Kind::on_demand_inputs });
}

// With a KV cache and no current step, the inputs of the next steps are missing. The first one has blocked the run
// since the compute side stopped; the others do not block it yet. Nothing of the log is listed here.
TEST(run_inputs_of_the_next_steps_block_only_at_the_first)
{
	OneLane fixture(1);  // on the last stage, where a step's input is stage 0's output
	fixture.begin_request();
	fixture.store_request();
	fixture.load_weights();
	CHECK(fixture.lane.advance() && fixture.lane.run()->kv_cache.last_step == before_first_step &&
		!has_all_stage_sums(fixture.lane));
	const std::vector<RunInput> run_inputs = list_run_inputs(fixture.lane, fixture.hosted_shard);
	CHECK(run_inputs.front().kind == Kind::on_demand_inputs);
	std::vector<ValueName> listed_inputs;
	for (const RunInput &run_input : run_inputs)
		if (run_input.kind == Kind::value)
			listed_inputs.push_back(run_input.name);
	std::vector<ValueName> inputs;
	for (int32_t step = 0; step < fetch_ahead_steps && step < fixture.lane.loaded_request()->steps.step_count();
		step++) {
		CHECK(fixture.lane.step_inputs_outputs(step).input.has_value());
		inputs.push_back(*fixture.lane.step_inputs_outputs(step).input);
	}
	CHECK(inputs.size() >= 2 && listed_inputs == inputs);
	for (const RunInput &run_input : run_inputs)
		if (run_input.kind == Kind::value)
			CHECK(run_input.blocked_since ==
				(run_input.name == inputs.front() ? BlockedSince::compute_stopped
								  : BlockedSince::not_blocking));
	CHECK(std::none_of(run_inputs.begin(), run_inputs.end(),
		[](const RunInput &run_input) { return run_input.kind == Kind::log; }));
}

// The key is the same while nothing changes. It changes when the request itself arrives, when the weights are loaded,
// and when the KV cache changes.
TEST(run_inputs_key_changes_with_the_request_the_weights_and_the_kv_cache)
{
	OneLane fixture(1);
	fixture.begin_request();
	const RunInputsKey without_request = make_run_inputs_key(fixture.lane, fixture.hosted_shard);
	CHECK(without_request == make_run_inputs_key(fixture.lane, fixture.hosted_shard) &&
		!without_request.has_request && without_request.shard == 1 &&
		without_request.kv_cache_step == no_step && without_request.computing_step == no_step);
	fixture.store_request();
	const RunInputsKey with_request = make_run_inputs_key(fixture.lane, fixture.hosted_shard);
	CHECK(!(with_request == without_request) && with_request.has_request);
	fixture.load_weights();
	const RunInputsKey loaded = make_run_inputs_key(fixture.lane, fixture.hosted_shard);
	CHECK(!(loaded == with_request) && loaded.loaded_shard == 1);
	CHECK(fixture.lane.advance());
	CHECK(!(make_run_inputs_key(fixture.lane, fixture.hosted_shard) == loaded) &&
		make_run_inputs_key(fixture.lane, fixture.hosted_shard).kv_cache_step == before_first_step &&
		make_run_inputs_key(fixture.lane, fixture.hosted_shard) ==
			make_run_inputs_key(fixture.lane, fixture.hosted_shard));
}

// The state of an all-reduce: every other shard's partial sum and the sum, each held or not. Once the whole sum is
// held, nothing is missing. In slices: this rank's slice of each, and the other slices of the sum. At the head's: first
// the partial sums that the shard gathers, which are not missing once it has its own. A value that arrives changes its
// own position alone; the whole sum changes them all.
TEST(run_inputs_allreduce_state_follows_what_the_lane_holds)
{
	const Layout layout = make_block_layout(2, 4, 16, 1);  // two stages of four shards; node 1 has rank 1
	OneLane fixture(1, OneLane::make_group_config(layout), layout);
	fixture.begin_request();
	const RequestId request = fixture.request;
	const int32_t shard = fixture.hosted_shard.current_shard();
	const auto store = [&](const ValueName &name) { fixture.lane.store_value(name, { 'v' }); };
	Allreduce allreduce{ 0, 0, sum_name(request, 0, 0, 3), {}, {} };
	for (int32_t other_shard = 0; other_shard < 4; other_shard++)
		allreduce.partial_sums.push_back(partial_sum_name(request, other_shard, 0, 3));
	AllreduceState state = make_allreduce_state(fixture.lane, shard, allreduce);
	CHECK(!state.is_done && state.sum.name == allreduce.sum && !state.sum.is_held &&
		state.partial_sums.size() == 3 && state.slices.empty() && state.size() == 4 &&
		state.gathered_count == 0);
	// the shard's own partial sum is not listed
	CHECK(state.partial_sums[0].name == allreduce.partial_sums[0] &&
		state.partial_sums[1].name == allreduce.partial_sums[2] && state.is_partial_sum_missing(1));
	store(allreduce.partial_sums[2]);
	const AllreduceChange partial_sum_change =
		update_allreduce_state(fixture.lane, shard, allreduce, state, allreduce.partial_sums[2]);
	CHECK(!partial_sum_change.is_all && partial_sum_change.positions == std::vector<size_t>{ 1 });
	CHECK(!state.is_partial_sum_missing(1) && state == make_allreduce_state(fixture.lane, shard, allreduce));
	store(allreduce.sum);
	CHECK(update_allreduce_state(fixture.lane, shard, allreduce, state, allreduce.sum).is_all);
	CHECK(state.is_done && make_allreduce_state(fixture.lane, shard, allreduce).is_done);
	// in slices
	Allreduce sliced_allreduce = allreduce;
	sliced_allreduce.number = 1;
	sliced_allreduce.sum = sum_name(request, 0, 1, 3);
	for (int32_t other_shard = 0; other_shard < 4; other_shard++)
		sliced_allreduce.partial_sums[(size_t)other_shard] = partial_sum_name(request, other_shard, 1, 3);
	sliced_allreduce.is_sliced = true;
	AllreduceState sliced_state = make_allreduce_state(fixture.lane, shard, sliced_allreduce);
	CHECK(sliced_state.sum.name == slice_name(sliced_allreduce.sum, 1) && sliced_state.partial_sums.size() == 3 &&
		sliced_state.partial_sums[0].name == slice_name(sliced_allreduce.partial_sums[0], 1) &&
		sliced_state.slices.size() == 3 && sliced_state.slices[0].name == slice_name(sliced_allreduce.sum, 0) &&
		sliced_state.size() == 7);
	store(slice_name(sliced_allreduce.sum, 2));
	const AllreduceChange slice_change = update_allreduce_state(
		fixture.lane, shard, sliced_allreduce, sliced_state, slice_name(sliced_allreduce.sum, 2));
	CHECK(!slice_change.is_all && slice_change.positions == std::vector<size_t>{ 3 + 1 + 1 });
	CHECK(sliced_state.slices[1].is_held);
	// the head's all-reduce: the shard gathers the partial sums of shards 5 and 6
	Allreduce gathering_allreduce{ 1, head_allreduce, sum_name(request, 1, head_allreduce, 3), {},
		{ partial_sum_name(request, 5, head_allreduce, 3), partial_sum_name(request, 6, head_allreduce, 3) } };
	for (int32_t other_shard = 4; other_shard < 8; other_shard++)
		gathering_allreduce.partial_sums.push_back(partial_sum_name(request, other_shard, head_allreduce, 3));
	AllreduceState gathering_state = make_allreduce_state(fixture.lane, shard, gathering_allreduce);
	CHECK(gathering_state.gathered_count == 2 && !gathering_state.has_own_partial_sum &&
		gathering_state.partial_sums.size() == 2 + 4 && gathering_state.is_partial_sum_missing(0) &&
		gathering_state.is_partial_sum_missing(2));
	// with its own partial sum here, the gathered ones are no longer needed
	store(partial_sum_name(request, 1, head_allreduce, 3));
	const AllreduceChange own_partial_sum_change = update_allreduce_state(fixture.lane, shard, gathering_allreduce,
		gathering_state, partial_sum_name(request, 1, head_allreduce, 3));
	CHECK(!own_partial_sum_change.is_all && own_partial_sum_change.positions == (std::vector<size_t>{ 0, 1 }));
	CHECK(gathering_state.has_own_partial_sum && !gathering_state.is_partial_sum_missing(0) &&
		!gathering_state.is_partial_sum_missing(1) && gathering_state.is_partial_sum_missing(2));
}
