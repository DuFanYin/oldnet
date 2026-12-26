// Tests of what the oracle takes for true (simulator/oracle/ground_truth.h) on a run stopped in its midst: where the request is, how far its nodes are, how far they get with
// what there is; then with the nodes of a shard gone, with a node given to it, and with few steps' values kept in memory
// (the logs hold the rest); and what
// a lane holds, before a request, with one, and with it done.
#include <algorithm>
#include <format>
#include <memory>
#include <set>

#include "simulator/oracle/ground_truth.h"
#include "simulator/run/build.h"
#include "simulator/run/run.h"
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
	sim->run_until(sim->env.queue.now + 5000000000ULL);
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
	// the first steps' values are in no node's memory, and in the logs of the nodes that made or took them: a node given
	// to shard 4 computes up from the request's first step, and the request need not be computed again
	const GroundTruth::Reach gone = truth.reach(1, truth.where(1));
	CHECK(!gone.whole && gone.lacks.starts_with("shard 4: no node on it"), gone.lacks);
	const GroundTruth::Reach given = truth.reach(1, truth.where(1), true);
	CHECK(given.whole && given.to[4] == 41, given.lacks);
	CHECK(truth.going_by() > 4000000000ULL && truth.repaired_by() > truth.going_by());
}

}	// namespace simulator
