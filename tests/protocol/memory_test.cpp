// Tests of what a node holds of the protocol's at most (protocol/memory.h): pinned on a small case, so that a change of
// the reckoning is seen; and how each bound goes with what it follows from.
#include "protocol/memory.h"
#include "tests/check.h"

using namespace protocol;

TEST(memory_bounds)
{
	const Layout l = block_layout(2, 2, 8, 1);	// two shards a stage, four shards
	Settings s;					// chunks of 8 tokens, 16 steps kept, 16 in flight: 32 steps
	ValueBytes b;
	b.sums = 100;
	b.allreduces = 2;
	b.ple_sum = 10;
	b.partial_most = 50;
	b.hand = 200;
	b.handoff = 300;
	const RequestValues v = request_values_most(l, s, b);
	CHECK(v.kept_layer == 32 * (8 * 100 + 2 * value_held) && v.kept_ple == 32 * (8 * 10 + value_held));
	CHECK(v.kept == 32 * (8 * (2 * 200 + 2 * 300) + 4 + 6 * value_held));
	CHECK(v.flight_layer == 8 * 100 + 2 * value_held && v.flight_ple == 8 * 10 + value_held);
	// the stage before's two parts of its handoff outweigh the other shard's part of an all-reduce
	CHECK(v.flight == 2 * 8 * 300 + 2 * 8 * 50 + 3 * 2 * value_held + 2 * 4 * 8 + 2 * value_held);
	CHECK(v.of_stage(10, true) == 10 * (v.kept_layer + v.flight_layer) + v.kept_ple + v.flight_ple + v.kept + v.flight &&
	      v.of_stage(10, false) == v.of_stage(10, true) - v.kept_ple - v.flight_ple);
	// more kept, more held; one shard a stage: no other shard's parts, no handoff
	Settings more = s;
	more.retention_steps = 32;
	CHECK(request_values_most(l, more, b).kept > v.kept && request_values_most(l, more, b).flight == v.flight);
	const RequestValues one = request_values_most(block_layout(2, 1, 4, 1), s, b);
	CHECK(one.flight == 2 * 2 * 8 + 2 * value_held && one.kept == 32 * (8 * 2 * 200 + 4 + 6 * value_held));
	// what it serves: a checkpoint, two ranges, the outbox's windows (its stage's others and the next stage's, a puller)
	const uint64_t serving = serving_most(l, s, b, 1000);
	CHECK(serving_most(l, s, b, 2000) == serving + 1000 && serving > 2 * 1024 * 1024 + 5 * 64 * 1024);
	Settings wide = s;
	wide.up_mbit = 40;	// twice the link up: twice the window
	CHECK(serving_most(l, wide, b, 1000) > serving + 5 * 64 * 1024);
	CHECK(checkpoints_held_most(l, s, 1000) == 3000 && checkpoints_held_most(block_layout(2, 2, 8, 2), s, 1000) == 4000);
	// two requests at once: each its values, what it serves and its checkpoints; one shard's two ranges for both
	Settings two = s;
	two.requests_at_once = 2;
	const RequestValues v2 = request_values_most(l, two, b);
	CHECK(v2.kept == 2 * v.kept && v2.flight_layer == 2 * v.flight_layer && v2.of_stage(10, true) == 2 * v.of_stage(10, true));
	CHECK(serving_most(l, two, b, 1000) == 2 * serving - 2 * (1024 * 1024 + value_held) && checkpoints_held_most(l, two, 1000) == 6000);
	CHECK(node_tables_most(l, two) > node_tables_most(l, s));
	// its tables: with the nodes, and with its link up (the pieces it gave in a timeout)
	CHECK(node_tables_most(block_layout(2, 2, 16, 1), s) > node_tables_most(l, s));
	Settings fast = s;
	fast.up_mbit = 100;
	CHECK(node_tables_most(l, fast) > node_tables_most(l, s));
}
