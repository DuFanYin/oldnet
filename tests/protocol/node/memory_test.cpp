// Tests of the most memory that the protocol takes on a node (max_memory_bytes). A small case is pinned, so that a
// change in the reckoning is seen. The rest tests what each bound grows with.
#include <cstdint>

#include "protocol/exchange/fetcher.h"
#include "protocol/exchange/local_values.h"
#include "protocol/membership/placement.h"
#include "protocol/node/memory.h"
#include "protocol/optimize/kept_asks.h"
#include "protocol/optimize/snapshots.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/request_headers.h"
#include "protocol/transport/datagram.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const Layout layout = make_block_layout(2, 2, 8, 1);  // two stages of two shards
constexpr int P = 2;
constexpr int chunk = 8;                // tokens of a step, by the settings
constexpr uint64_t range = 512 * 1024;  // bytes of a range, by the settings
constexpr uint64_t window = 64 * 1024;  // windows are multiples of this

// The steps whose values a node holds whole: the one it computes and the next, two that are not written yet, and five
// that it backfills its log with at once (its downlink is five times its uplink).
constexpr uint64_t steps = 9;
static_assert(steps == fetch_ahead_steps + max_unwritten_steps + 5);

BytesPerToken value_bytes()
{
	BytesPerToken bytes_per_token;
	bytes_per_token.sums = 100;
	bytes_per_token.allreduces = 2;
	bytes_per_token.ple_sum = 10;
	bytes_per_token.max_partial_sum = 50;
	bytes_per_token.stage_output = 200;
	bytes_per_token.handoff = 300;
	return bytes_per_token;
}

// With the settings' own group config and timing, and steps of one chunk.
MemoryBudget budget(const Settings &settings = {}, const Layout &on_layout = layout)
{
	return max_memory_bytes(
		on_layout, make_group_config(settings, {}), make_timing(settings), settings.chunk_len, value_bytes());
}

}  // namespace

TEST(memory_counts_the_values_of_the_request_computed)
{
	const BytesPerToken bytes_per_token = value_bytes();
	const RunValuesBudget values = budget().run_values;
	CHECK(values.whole_per_layer == steps * (chunk * bytes_per_token.sums + 2 * value_overhead_bytes));
	CHECK(values.whole_ple == steps * (chunk * bytes_per_token.ple_sum + value_overhead_bytes));
	CHECK(values.whole_rest ==
		steps *
			(chunk * (P * bytes_per_token.stage_output + P * bytes_per_token.handoff) + 4 +
				6 * value_overhead_bytes));
	CHECK(values.current_step_per_layer == chunk * bytes_per_token.sums + 2 * value_overhead_bytes);
	CHECK(values.current_step_ple == chunk * bytes_per_token.ple_sum + value_overhead_bytes);
	// The two partial sums of the previous stage's handoff take more than the other shard's partial sum of an
	// all-reduce. Each value that arrives may also hold a parity, which takes a piece's bytes.
	const uint64_t arriving_value = value_overhead_bytes + piece_bytes;
	CHECK(values.current_step_rest ==
		2 * chunk * bytes_per_token.handoff + 2 * chunk * bytes_per_token.max_partial_sum +
			3 * 2 * arriving_value + 2 * 4 * 8 + 2 * arriving_value);
	constexpr bool with_ple = true, without_ple = false;
	CHECK(values.bytes_on_stage(10, with_ple) ==
		10 * (values.whole_per_layer + values.current_step_per_layer) + values.whole_ple +
			values.current_step_ple + values.whole_rest + values.current_step_rest);
	CHECK(values.bytes_on_stage(10, without_ple) ==
		values.bytes_on_stage(10, with_ple) - values.whole_ple - values.current_step_ple);

	// one step held whole, as its log has it
	const RunValuesBudget step = step_values_budget(layout, chunk, bytes_per_token);
	CHECK(steps * step.whole_rest == values.whole_rest && steps * step.whole_per_layer == values.whole_per_layer &&
		step.current_step_rest == 0);
	// A downlink twice as fast takes five more providers at once, so the log is backfilled with five more steps.
	// With one shard a stage there are no other shards' partial sums and no handoff.
	const RunValuesBudget with_more_providers = budget({ .down_mbit = 200 }).run_values;
	CHECK(with_more_providers.whole_rest == (steps + 5) * step.whole_rest &&
		with_more_providers.current_step_rest == values.current_step_rest);
	const RunValuesBudget one_shard = budget({}, make_block_layout(2, 1, 4, 1)).run_values;
	CHECK(one_shard.current_step_rest == 2 * 2 * 8 + 2 * arriving_value);
	CHECK(one_shard.whole_rest ==
		steps * (chunk * 2 * bytes_per_token.stage_output + 4 + 6 * value_overhead_bytes));
}

TEST(memory_counts_what_is_held_for_other_nodes)
{
	// What it reads from its storage for others: six ranges of weights (three for a first copy, three for an extra
	// copy), as many bytes as three more from its logs for a backfill and, where snapshots are taken, another three
	// for the partial sums that extra copies of them come with, and six of the longest values of a step
	// (three that it is to give, three that it only holds).
	const GroupConfig group_config = make_group_config({}, {});
	const uint64_t step_value = max_step_value_bytes(group_config.model, chunk);
	const uint64_t reads = 12 * (range + value_overhead_bytes) + 6 * (step_value + value_overhead_bytes);
	CHECK(group_config.snapshot_every > 0 && LocalValues::max_read_bytes(group_config, step_value) == reads);
	CHECK(LocalValues::max_read_bytes(make_group_config({ .snapshot_every = 0 }, {}), step_value) ==
		reads - 3 * (range + value_overhead_bytes));
	// That, and the windows that wait for its uplink.
	const uint64_t for_peers = budget().for_peers;
	CHECK(for_peers > reads + 9 * window);
	// twice the uplink: windows twice as large
	CHECK(budget({ .up_mbit = 40 }).for_peers > for_peers + 5 * window);
}

// What it pulls: two ranges from each of five providers (its downlink is five times its uplink), and one that waits
// while another is written (StoredObjects::max_unwritten_ranges). With twice the downlink, ten more.
TEST(memory_counts_what_is_on_its_way_into_the_storage)
{
	const uint64_t ranges = 11 * (range + value_overhead_bytes);
	CHECK(budget({ .snapshot_every = 0 }).to_storage == ranges);
	CHECK(budget({ .down_mbit = 200, .snapshot_every = 0 }).to_storage == 21 * (range + value_overhead_bytes));
	// Where snapshots are taken: the one that it saved, as large as the largest stage's with every position filled,
	// the ranges of the one that it pulls, three if the largest has no more, and ten values of a chunk for the
	// logs.
	const Settings settings;
	ModelShape model(2);
	model.stages[0].snapshot_bytes = range;
	model.stages[1].snapshot_bytes = 2 * range;
	model.stages[1].snapshot_position_bytes = 1;
	const uint64_t largest_snapshot = 2 * range + static_cast<uint64_t>(settings.n_ctx);
	CHECK(max_memory_bytes(layout, make_group_config(settings, model), make_timing(settings), chunk, value_bytes())
			.to_storage ==
		ranges + largest_snapshot + 3 * (range + value_overhead_bytes) +
			10 * (max_step_value_bytes(model, chunk) + value_overhead_bytes));
	// And which ranges are written, one bit each, of the largest stored object: 3 GiB of tables are 6144 ranges.
	ModelShape big_model(1);
	big_model.stages[0].tables_bytes = 3ull << 30;
	CHECK(HostedShard::max_memory_bytes(make_group_config({ .snapshot_every = 0 }, big_model)) ==
		11 * (range + value_overhead_bytes) + 6144 / 8);
}

// A downlink with room for five more providers fetches ten more ranges of weights, and five more steps to backfill the
// log. Each step is its input and four sums: the handoff's, two of its stage, the head's. Where snapshots are taken, a
// step's output is one more, and as many ranges of a snapshot are fetched as of weights.
TEST(memory_counts_the_names_of_the_steps_being_backfilled)
{
	ModelShape model(2);
	for (ModelShape::StageShape &stage : model.stages)
		stage.allreduces.resize(2);
	const auto names = [&](double down_mbit, int snapshot_every) {
		const Settings settings{ .down_mbit = down_mbit, .snapshot_every = snapshot_every };
		const GroupConfig group_config = make_group_config(settings, model);
		return Fetcher::max_asked_names(layout, group_config, 8, Snapshots::max_fetched_names(group_config));
	};
	CHECK(names(200, 0) - names(100, 0) == 5 * 5 + 5 * 2);
	CHECK(names(200, 128) - names(100, 128) == 5 * 6 + 5 * 2 + 5 * 2);
	// Without all-reduces a step's sums are the handoff's and the head's. For each name there is a fetch, what is
	// known of a kept ask, and at most one node more whose values are counted. Each provider has a slot.
	const uint64_t more_names = 5 * 3 + 5 * 2, bytes_per_slot = 16;
	CHECK(budget({ .down_mbit = 200, .snapshot_every = 0 }).bookkeeping -
			budget({ .down_mbit = 100, .snapshot_every = 0 }).bookkeeping ==
		more_names *
				(FetchTable::bytes_per_name(GroupConfig{}.range_bytes) +
					KeptAskFetcher::bytes_per_name() + 48) +
			5 * bytes_per_slot);
}

// For each stage with tables a node keeps which rows were asked for while a token is missing. The rows themselves add
// nothing, however many tokens a step has: they are read within the quota of what is read from the logs.
TEST(memory_for_peers_counts_no_bytes_of_table_rows)
{
	Layout no_tables = layout, two_stages = layout;
	no_tables.table_stages = {};
	two_stages.table_stages = { 0, 1 };
	const uint64_t jobs = P * fetch_ahead_steps * value_overhead_bytes;
	for (const int chunk_len : { chunk, 8 * chunk }) {
		const Settings settings{ .chunk_len = chunk_len };
		const uint64_t without = budget(settings, no_tables).for_peers;
		CHECK(budget(settings).for_peers == without + jobs &&
			budget(settings, two_stages).for_peers == without + 2 * jobs);
	}
}

// The uplink counts by the pieces that a node sent within a failure timeout.
TEST(memory_of_the_tables_grows_with_nodes_uplink_and_request_length)
{
	const uint64_t tables = budget().bookkeeping;
	CHECK(budget({}, make_block_layout(2, 2, 16, 1)).bookkeeping > tables);
	CHECK(budget({ .up_mbit = 100 }).bookkeeping > tables);
	// A position of a request takes a token as received, a token as read, and its place in the header. Each
	// requester it keeps takes an entry.
	const uint64_t n_ctx = Settings{}.n_ctx, bytes_per_position = 2 * 4 + RequestHeaders::bytes_per_token;
	// in the pieces of a request that is arriving, one from each requester
	const uint64_t arriving_bytes_per_position = 4;
	CHECK(budget({ .n_ctx = 2 * static_cast<int>(n_ctx) }).bookkeeping - tables ==
		n_ctx * (bytes_per_position + Settings{}.max_requesters * arriving_bytes_per_position));
	CHECK(RequestHeaders::max_memory_bytes(static_cast<int>(n_ctx), 3) ==
		n_ctx * bytes_per_position + 3 * RequestHeaders::bytes_per_requester);
}
