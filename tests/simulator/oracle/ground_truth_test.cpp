// Tests of what the oracle takes for true (simulator/oracle/ground_truth.h) on a run stopped in its midst: whether a
// request can be computed by the nodes there are; where the request is, how far its nodes are, how far they get with
// what there is; then with the nodes of a shard gone, with a node given to it, and with few steps' values kept; and what
// a lane holds, before a request, with one, and with it done.
#include <algorithm>
#include <format>
#include <memory>
#include <set>

#include "simulator/oracle/ground_truth.h"
#include "simulator/run.h"
#include "tests/simulator/harness.h"

using namespace protocol;

namespace simulator {

namespace {

// the scenarios' cluster (simulator/scenarios/suite.cpp): 3 stages of 3 shards, 22 nodes, shard 4's nodes 4 and 13; a
// prompt of 20 tokens (steps 0 - 2) and 40 more (to step 41), run to 12 s, some seven tokens in
std::unique_ptr<SimulatedCluster> midway(int retention)
{
	SimulateOptions o;
	o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3, o.n_gen = 40;
	o.set.retention_steps = retention;
	std::unique_ptr<SimulatedCluster> sim = build(o, 1);
	sim->run_until(12000000000ULL);
	return sim;
}

}	// namespace

// Two stages of one shard, three nodes each (0, 2, 4 and 1, 3, 5), each storage its node's own shard; node 5 is the
// coordinator, the first of the order. A request takes three nodes. Nodes 1 and 3 killed, one of shard 0's goes to shard
// 1 and pulls its weights of node 5, whose storage alone has them
TEST(feasible_by_what_the_storages_hold)
{
	SimulateOptions o;
	o.G = 2, o.P = 1, o.replication = 3, o.spares = 0, o.store = 1, o.n_gen = 60;
	const std::unique_ptr<SimulatedCluster> sim = build(o, 1);
	const GroundTruth truth(*sim);
	sim->run_until(10000000000ULL);
	CHECK(truth.there() == (std::set<int>{ 0, 1, 2, 3, 4, 5 }) && truth.feasible(truth.there()));
	CHECK(truth.feasible({ 0, 2, 5 }));				// as few as can do
	CHECK(!truth.feasible({ 0, 5 }));				// one fewer: every shard is stored, none is left for the role
	CHECK(!truth.feasible({ 0, 2, 4 }) && truth.unstored({ 0, 2, 4 }) == 1);	// enough of them, and shard 1 in no storage
	sim->power_off(1);
	sim->power_off(3);
	sim->net_changed();
	CHECK(truth.there() == (std::set<int>{ 0, 2, 4, 5 }));
	sim->run_until(80000000000ULL);
	int moved = -1;
	for (int x : { 0, 2, 4 })
		if (truth.on_shard(x) == 1)
			moved = x;
	CHECK(moved >= 0, "no node went to shard 1");
	// the last copy of shard 1 is one that was pulled, by a node the layout has on shard 0: three nodes can do
	sim->power_off(5);
	sim->net_changed();
	CHECK(truth.there() == (std::set<int>{ 0, 2, 4 }) && truth.feasible(truth.there()));
	// the last copy of shard 0 is with that node, which has left the shard: three nodes can do, node 3 back among them
	sim->restart(3);
	CHECK(truth.feasible({ moved, 3, 5 }));
	// ... and the same with no tables in its storage, which stage 0 reads: they cannot, though every shard is stored
	sim->nodes[(size_t)moved].store.tables.clear();
	CHECK(!truth.feasible({ moved, 3, 5 }) && truth.unstored({ moved, 3, 5 }) == 0);
	CHECK(truth.feasible(truth.there()));				// (the others of shard 0 hold them)
}

TEST(reach_of_a_run_midway)
{
	const std::unique_ptr<SimulatedCluster> sim = midway(16);
	const GroundTruth truth(*sim);
	const GroundTruth::Where w = truth.where(1);
	CHECK(w.lane == 0 && w.admission == (Admission{ 1, RequestId{ 22, 1 } }) && w.attempt == Attempt{} && !w.done);
	CHECK(truth.where(2).lane == -1);
	CHECK(truth.held(0) == w && truth.held(1).lane == -1);		// the lane holds it; there is no other lane
	// node 21 holds the coordinator's role: on no shard, its shard's others are
	CHECK(truth.on_shard(21) == -1 && truth.on_shard(3) == 3 && truth.on_shard(12) == 3 && truth.on_shard(13) == 4);
	const GroundTruth::Reach r = truth.reach(1, w);
	const int32_t had = (int32_t)sim->requester_of(1)->tokens().out().size();
	CHECK(r.whole && r.last == 41 && r.lacks.empty() && r.next >= 0);
	CHECK(std::all_of(r.from.begin(), r.from.end(), [&](int32_t s) { return s >= had - 1 && s <= had + 3; }), std::format("{} tokens", had));
	CHECK(std::all_of(r.to.begin(), r.to.end(), [](int32_t s) { return s == 41; }));

	// both nodes of shard 4 gone: nothing past what stage 2 has of stage 1; a node given to it computes it again from the
	// empty KV cache, by the values kept
	sim->power_off(4);
	sim->power_off(13);
	sim->net_changed();
	const GroundTruth::Reach gone = truth.reach(1, truth.where(1));
	CHECK(!gone.whole && gone.from[4] == NONE && gone.to[4] == NONE && gone.to[8] < 41 && gone.lacks.starts_with("shard 4: no node on it"), gone.lacks);
	const GroundTruth::Reach given = truth.reach(1, truth.where(1), true);
	CHECK(given.whole && given.to[4] == 41, given.lacks);
}

// A lane holds nothing before a request is admitted to it; then that request, and still, done, once its requester has
// every token: until the lane's next
TEST(held_by_a_lane)
{
	SimulateOptions o;
	o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3, o.n_gen = 4;
	const std::unique_ptr<SimulatedCluster> sim = build(o, 1);
	const GroundTruth truth(*sim);
	CHECK(truth.held(0).lane == -1);
	sim->run_until(60000000000ULL, [&] { return sim->requester_of(1) && sim->requester_of(1)->done(); });
	CHECK(sim->requester_of(1) && sim->requester_of(1)->done(), "the request is not done in a minute");
	const GroundTruth::Where w = truth.where(1);
	sim->run_until(sim->world.queue.now + 5000000000ULL);
	const GroundTruth::Where h = truth.held(0);
	CHECK(h.lane == 0 && h.admission == w.admission && h.done);
}

TEST(reach_with_few_values_kept)
{
	const std::unique_ptr<SimulatedCluster> sim = midway(2);
	const GroundTruth truth(*sim);
	CHECK(truth.reach(1, truth.where(1)).whole);
	sim->power_off(4);
	sim->power_off(13);
	sim->net_changed();
	// the first steps' values are gone: a node given to shard 4 does not get past its start, and the request is to be
	// computed again
	const GroundTruth::Reach given = truth.reach(1, truth.where(1), true);
	CHECK(!given.whole && given.to[4] == EMPTY && given.lacks.starts_with("shard 4 at step 0:"), given.lacks);
	GroundTruth::Where again = truth.where(1);
	again.attempt = Attempt{ 1, EMPTY };	// every node from the start: whole, with the node given
	CHECK(truth.reach(1, again, true).whole);
	CHECK(truth.going_by() > 4000000000ULL && truth.repaired_by() > truth.going_by());
}

}	// namespace simulator
