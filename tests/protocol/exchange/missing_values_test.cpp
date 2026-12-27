// Tests of what a node asks for (protocol/exchange/missing_values.h): the ranges its storage pulls, what its headers
// lack, and what the run's missing inputs need. The missing values that are updated in place always equal those
// computed from scratch.
#include <cstdint>
#include <format>
#include <set>
#include <vector>

#include "protocol/exchange/fetcher.h"
#include "protocol/exchange/missing_values.h"
#include "protocol/serving/on_demand_values.h"
#include "tests/check.h"
#include "tests/protocol/exchange/peers_fixture.h"
#include "tests/protocol/serving/lane_fixture.h"

using namespace protocol;
using lane_fixture::OneLane;

namespace {

// the weights of each shard have eight ranges
GroupConfig eight_ranges(const Layout &layout)
{
	GroupConfig group_config = OneLane::make_group_config(layout);
	for (int stage = 0; stage < layout.G; stage++)
		group_config.model.stages[(size_t)stage].weights_bytes = 8 * group_config.range_bytes;
	return group_config;
}

std::vector<ValueName> names(const std::vector<MissingValue> &missing_values)
{
	std::vector<ValueName> out;
	for (const MissingValue &missing_value : missing_values)
		out.push_back(missing_value.name);
	return out;
}

}  // namespace

// The first copy of the weights of the node's shard is pulled with two ranges from each provider and takes that many
// slots. An extra copy has the lowest priority and takes no slots, and while something more urgent is fetched, only the
// ranges already asked for go on.
TEST(missing_values_have_two_ranges_for_each_provider)
{
	const Layout layout = make_block_layout(2, 1, 5, 1);
	OneLane node(0, eight_ranges(layout), layout);  // node 0 on shard 0, its storage empty
	const FetchTable empty_table;
	// nothing is being pulled yet
	CHECK(find_weights_to_fetch(node.hosted_shard, empty_table, 2, true, false).missing_values.empty());
	CHECK(node.hosted_shard.start_pull() && node.hosted_shard.is_pulling_own_shard() &&
		!is_pulling_extra_copy(node.hosted_shard, true) && is_pulling_extra_copy(node.hosted_shard, false));
	const int max_providers = node.env.config.link.max_providers();
	const WeightsToFetch from_one = find_weights_to_fetch(node.hosted_shard, empty_table, 1, true, false);
	const WeightsToFetch from_two = find_weights_to_fetch(node.hosted_shard, empty_table, 2, true, false);
	const WeightsToFetch from_many =
		find_weights_to_fetch(node.hosted_shard, empty_table, max_providers, true, false);
	CHECK(from_one.missing_values.size() == (size_t)HostedShard::ranges_per_provider && from_one.slot_count == 1 &&
		from_one.missing_values[0].name == weights_name(0, 0) &&
		from_one.missing_values[0].priority == Priority::background);
	CHECK(max_providers >= 2 && from_two.missing_values.size() == 2 * (size_t)HostedShard::ranges_per_provider &&
		from_two.slot_count == 2);
	CHECK(from_many.missing_values.size() ==
			std::min<size_t>(8, (size_t)(max_providers * HostedShard::ranges_per_provider)) &&
		from_many.slot_count == std::min(max_providers, 8));
	// an extra copy
	const WeightsToFetch extra_copy = find_weights_to_fetch(node.hosted_shard, empty_table, 2, false, false);
	CHECK(extra_copy.missing_values.size() == from_two.missing_values.size() && extra_copy.slot_count == 0 &&
		extra_copy.missing_values[0].priority == Priority::extra_copy);
	FetchTable table;
	table.replace_all({ MissingValue{ weights_name(0, 1) } });
	const WeightsToFetch while_pressed = find_weights_to_fetch(node.hosted_shard, table, 2, false, true);
	CHECK(names(while_pressed.missing_values) == std::vector<ValueName>{ weights_name(0, 1) } &&
		while_pressed.slot_count == 0);
	// the first copy goes on regardless
	CHECK(find_weights_to_fetch(node.hosted_shard, table, 2, true, true).missing_values.size() ==
		from_two.missing_values.size());
}

// What a header lacks is asked from the node that said it has it, while that node answers. The request itself comes
// first, then its tokens from the first missing one up to what that node has. At most max_header_names are asked for at
// once, and none that the run is fetching. Once the header has caught up, the entry is dropped.
TEST(missing_values_of_a_header_are_asked_from_the_node_that_reported_them)
{
	using namespace peers_fixture;
	World world;  // node 1's records of who answers
	OneLane node(1);
	node.begin_request();  // its headers know only the name of the request
	const uint64_t now = 300;
	HeaderSources request_holders;
	request_holders.record_report(node.headers, 3, RequestReport{ node.request, 50 });
	// node 3 was never heard from
	CHECK(request_holders.sources().size() == 1 &&
		find_header_values_to_fetch(
			world.membership.peer_records, node.headers, request_holders.sources(), nullptr, now)
			.empty());
	world.receive_record(3, 1, 2, 150, 200);
	const std::vector<MissingValue> first = find_header_values_to_fetch(
		world.membership.peer_records, node.headers, request_holders.sources(), nullptr, now);
	CHECK(first.size() == 1 && first[0].name == request_name(node.request) && first[0].likely_holder == 3 &&
		first[0].only_from_likely_holder && first[0].priority == Priority::background &&
		first[0].blocked_since == BlockedSince::not_blocking);
	node.store_request();  // the prompt is one step: tokens are missing from step 1 on
	const int32_t first_missing = node.headers.first_missing_token_step(node.request);
	const std::vector<MissingValue> tokens = find_header_values_to_fetch(
		world.membership.peer_records, node.headers, request_holders.sources(), nullptr, now);
	CHECK(tokens.size() == (size_t)max_header_names && tokens[0].name == token_name(node.request, first_missing) &&
		tokens.back().name == token_name(node.request, first_missing + max_header_names - 1));
	FetchTable run_table;
	run_table.replace_all({ MissingValue{ token_name(node.request, first_missing) } });
	CHECK(find_header_values_to_fetch(
		      world.membership.peer_records, node.headers, request_holders.sources(), &run_table, now)[0]
			.name == token_name(node.request, first_missing + 1));
	request_holders.drop_outdated(node.headers);
	CHECK(request_holders.sources().size() == 1);
	// node 3 has one token more than this node, and that token arrives
	request_holders.record_report(
		node.headers, 3, RequestReport{ node.request, node.headers.consecutive_token_count(node.request) + 1 });
	node.headers.store_value(token_name(node.request, first_missing), encode_token(7));
	request_holders.drop_outdated(node.headers);
	CHECK(request_holders.sources().empty());
}

// Which values are asked for each missing input. The request itself is asked from the node said to have it. A value is
// asked for unless the lane has it. The log backfill comes last: it asks nodes of the same stage, blocks nothing, and
// leaves out what a log here already has.
TEST(missing_values_follow_from_the_run_inputs)
{
	OneLane node(1);
	node.begin_request();
	OnDemandValues on_demand_values(node.lane, node.hosted_shard, node.compute, node.store);
	std::vector<RunInput> inputs = list_inputs_with_backfill(node.lane, node.hosted_shard, {});
	CHECK(inputs.size() == 1 && inputs[0].kind == RunInput::Kind::request);
	const std::vector<MissingValue> request =
		values_for_input(RunContext{ node.lane, node.hosted_shard, on_demand_values, 3 }, inputs[0]);
	CHECK(request.size() == 1 && request[0].name == request_name(node.request) && request[0].likely_holder == 3 &&
		request[0].priority == Priority::step && !request[0].is_for_log);
	CHECK(find_missing_values(RunContext{ node.lane, node.hosted_shard, on_demand_values, 3 }, inputs) == request);
	node.store_request();
	// its header has it
	CHECK(values_for_input(RunContext{ node.lane, node.hosted_shard, on_demand_values, 3 }, inputs[0]).empty());
	RunInput value;
	value.name = stage_output_name(node.request, 0, 1);
	value.blocked_since = BlockedSince::compute_stopped;
	const std::vector<MissingValue> missing_values =
		values_for_input(RunContext{ node.lane, node.hosted_shard, on_demand_values, -1 }, value);
	CHECK(missing_values.size() == 1 && missing_values[0].name == value.name &&
		missing_values[0].blocked_since == BlockedSince::compute_stopped &&
		missing_values[0].likely_holder == -1);
	node.lane.store_value(value.name, encode_stage_output({ 7 }, std::vector<char>{ 'h' }));
	CHECK(values_for_input(RunContext{ node.lane, node.hosted_shard, on_demand_values, -1 }, value).empty());
	// the log backfill comes after what the run needs to go on
	const std::vector<ValueName> log_backfill = find_log_backfill(node.env, node.lane, 2, 0);
	inputs = list_inputs_with_backfill(node.lane, node.hosted_shard, log_backfill);
	const std::vector<RunInput> run_inputs = list_run_inputs(node.lane, node.hosted_shard);
	CHECK(!log_backfill.empty() && inputs.size() == run_inputs.size() + log_backfill.size() &&
		run_inputs.size() == 1);
	for (size_t index = 0; index < log_backfill.size(); index++) {
		const RunInput &input = inputs[run_inputs.size() + index];
		CHECK(input.kind == RunInput::Kind::log && input.name == log_backfill[index] &&
			input.blocked_since == BlockedSince::not_blocking);
		const std::vector<MissingValue> log_values =
			values_for_input(RunContext{ node.lane, node.hosted_shard, on_demand_values, -1 }, input);
		CHECK(log_values.size() == 1 && log_values[0].is_for_log &&
			log_values[0].priority == Priority::background &&
			log_values[0].blocked_since == BlockedSince::not_blocking);
	}
	node.lane.store_value(log_backfill[0], encode_stage_output({ 7 }, std::vector<char>{ 'h' }));  // being written
	const std::vector<ValueName> remaining = find_log_backfill(node.env, node.lane, 2, 0);
	CHECK(log_backfill[0].kind == ValueKind::stage_output &&
			std::find(remaining.begin(), remaining.end(), log_backfill[0]) == remaining.end(),
		log_backfill[0].str());
	// the slots the weights take are not available to the backfill
	CHECK(find_log_backfill(node.env, node.lane, 2, node.env.config.link.max_providers()).empty() &&
		find_log_backfill(node.env, node.lane, no_step, 0).empty());
}

// An all-reduce that is being fetched is updated value by value. Whatever values are stored and dropped, in any order,
// its missing values equal those computed from scratch. This includes the head, which gathers partial sums of other
// stages, and all-reduces in slices. While the sum is missing it is asked only from a holder, and each missing partial
// sum is asked for.
TEST(missing_values_of_an_all_reduce_updated_in_place_equal_those_from_scratch)
{
	uint32_t random_state = 12345;
	const auto random_below = [&](uint32_t limit) {
		return (random_state = random_state * 1103515245u + 12345u) / 65536u % limit;
	};
	int done_count = 0,
	    missing_sum_count = 0;  // how often an all-reduce was done, and how often its sum was missing
	for (const bool is_sliced : { false, true }) {
		// two stages of four shards, two nodes each; node 1 is on shard 1
		const Layout layout = make_block_layout(2, 4, 16, 1);
		OneLane node(1, OneLane::make_group_config(layout), layout);
		node.begin_request();
		OnDemandValues on_demand_values(node.lane, node.hosted_shard, node.compute, node.store);
		const RequestId request = node.request;
		const auto make_input = [&](uint8_t allreduce, bool is_head) {
			RunInput input;
			input.kind = RunInput::Kind::allreduce;
			input.step = 3;
			input.allreduce = Allreduce{ 0, allreduce, sum_name(request, 0, allreduce, 3), {}, {} };
			input.allreduce.is_sliced = is_sliced && !is_head;
			for (int32_t shard = 0; shard < 4; shard++)
				input.allreduce.partial_sums.push_back(partial_sum_name(request, shard, allreduce, 3));
			if (is_head)
				input.allreduce.gathered_partial_sums = { partial_sum_name(request, 5, allreduce, 3),
					partial_sum_name(request, 6, allreduce, 3) };
			return input;
		};
		std::vector<RunInput> inputs = { make_input(0, false), make_input(1, false),
			make_input(head_allreduce, true) };
		FetchTable fetch_table;
		RunInputTable missing_value_table;
		for (int change = 0; change < 6000; change++) {
			const bool is_laid_out_again = change == 0 || random_below(40) == 0;
			const Allreduce &changed_allreduce = inputs[random_below(3)].allreduce;
			std::vector<ValueName> candidates{ changed_allreduce.sum,
				changed_allreduce.partial_sums[random_below(4)],
				partial_sum_name(request, 1, changed_allreduce.number, 3) };
			if (!changed_allreduce.gathered_partial_sums.empty())
				candidates.push_back(changed_allreduce.gathered_partial_sums[random_below(2)]);
			const ValueName name = candidates[random_below((uint32_t)candidates.size())];
			// a value is stored, or dropped
			const ValueName changed_name =
				is_sliced && changed_allreduce.number != head_allreduce && random_below(3)
				? slice_name(name, (int)random_below(4))
				: name;
			if (node.lane.find_value(changed_name))
				node.lane.drop_on_demand_values({ changed_name });
			else
				node.lane.store_on_demand_value(changed_name, { 'v' });
			for (RunInput &entry : inputs)
				entry.blocked_since = is_laid_out_again && random_below(2)
					? BlockedSince::compute_stopped
					: entry.blocked_since;
			std::vector<RunInput> new_inputs = inputs;
			const RunContext run_context{ node.lane, node.hosted_shard, on_demand_values, -1 };
			ChangeList changes;
			changes.held_changed = { changed_name };
			missing_value_table.update(
				run_context, is_laid_out_again ? &new_inputs : nullptr, changes, fetch_table);
			if (fetch_table.missing_values() != find_missing_values(run_context, inputs)) {
				CHECK(false, std::format("after {} changes, in slices {}", change, is_sliced));
				return;
			}
			for (const RunInputTable::InputEntry &entry : missing_value_table.inputs())
				done_count += entry.allreduce->is_done;
			// once this shard's own partial sum of the head is here, the ones it gathers are not needed;
			// nothing that is here is asked for
			for (const MissingValue &missing_value : fetch_table.missing_values())
				missing_sum_count += missing_value.can_be_summed_here;
			for (const MissingValue &missing_value : fetch_table.missing_values())
				CHECK(!node.lane.has_locally(missing_value.name) &&
					!(node.lane.has_locally(partial_sum_name(request, 1, head_allreduce, 3)) &&
						(missing_value.name.stage_or_shard == 5 ||
							missing_value.name.stage_or_shard == 6) &&
						missing_value.name.kind == ValueKind::partial_sum));
		}
	}
	CHECK(done_count > 1000 && missing_sum_count > 1000);
}
