// Tests of what the oracle takes for true (simulator/oracle/ground_truth.h) on a run stopped in its midst: how far the
// request is made and each node's KV cache is, and what is left of it with a shard's nodes gone; the nodes to be counted
// on, by what is cut; and what the lane holds, before a request, with one, and with it done.
#include <format>
#include <memory>
#include <vector>

#include "simulator/oracle/ground_truth.h"
#include "simulator/run/build.h"
#include "tests/simulator/harness.h"

using namespace protocol;

namespace simulator {

namespace {

// the scenarios' cluster (simulator/scenarios/suite.cpp): 3 stages of 3 shards, 22 nodes, shard 4's nodes 4 and 13,
// shard 8's 8 and 17; a prompt of 20 tokens (steps 0 - 2) and n_gen more
std::unique_ptr<SimulatedCluster> cluster(int n_gen)
{
	SimulateOptions o;
	o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3, o.n_gen = n_gen;
	return build(o, 1);
}

}	// namespace

// 12 s in, some seven tokens made
TEST(made_of_a_run_midway)
{
	const std::unique_ptr<SimulatedCluster> sim = cluster(40);
	const GroundTruth truth(*sim);
	CHECK(truth.world().empty());	// (no node has started)
	sim->run_until(500000000ULL);
	CHECK(truth.world().size() == 22, std::format("{} nodes", truth.world().size()));
	CHECK(!truth.known(1, truth.world()) && truth.made(1, truth.world(), true) == NONE, std::format("step {}", truth.made(1, truth.world(), true)));
	CHECK(sim->nodes[6].machine.node->record().prompt && truth.step(6, 1) == EMPTY && truth.made(1, truth.world(), true) == EMPTY,
	sim->run_until(12000000000ULL);
	const std::vector<int> all = truth.world();
	// node 21 holds the coordinator's role: on no shard, its shard's others are
	CHECK(truth.on_shard(21) == -1 && truth.serves(21) == -1 && truth.step(21, 1) == NONE && truth.on_shard(3) == 3 && truth.on_shard(12) == 3 &&
	      truth.on_shard(13) == 4 && truth.serves(13) == 4);
	const int32_t had = (int32_t)sim->requester_of(1)->tokens().out().size(), made = truth.made(1, all, false);
	CHECK(all.size() == 22 && truth.known(1, all) && had > 3 && made >= had + 1 && made <= had + 3, std::format("step {}, {} tokens", made, had));
	CHECK(truth.step(4, 1) >= made - 1 && truth.step(4, 2) == EMPTY);
	// the last stage's nodes gone: what is left of the steps made is the tokens the others have; the last stage's logs say
	// it too; and of no node nothing
	std::vector<int> others;
	for (int x : all)
		if (x % 9 < 6)
			others.push_back(x);
	CHECK(truth.known(1, others) && truth.made(1, others, true) <= made && truth.made(1, { 6, 7, 8 }, true) >= made - 1);
	CHECK(truth.made(1, {}, true) == NONE);
}

// The nodes to be counted on: all; the larger side of a cut; without one stopped; none, two that run cut from each other
// and both reaching the rest
TEST(world_by_what_is_cut)
{
	const std::unique_ptr<SimulatedCluster> sim = cluster(40);
	const GroundTruth truth(*sim);
	sim->run_until(1000000000ULL);
	CHECK(truth.world().size() == 22 && truth.joined(22, truth.world()));
	const int side = sim->add_cut({ 0, 1, 2, 3, 22 }, {});
	CHECK(truth.world().size() == 18 && truth.world().front() == 4 && !truth.joined(22, truth.world()) && truth.joined(22, { 0, 1 }));
	sim->remove_cut(side);
	sim->stop(5);
	CHECK(truth.world().size() == 21);
	sim->resume(5);
	const int two = sim->add_cut({ 0 }, { 1 });
	CHECK(truth.world().empty());
	sim->stop(1);
	CHECK(truth.world().size() == 21);
	sim->resume(1);
	sim->remove_cut(two);
	const int oneway = sim->add_cut({ 0 }, { 1 }, true);
	CHECK(truth.world().empty());
	sim->remove_cut(oneway);
	CHECK(truth.world().size() == 22);
}

// The lane holds nothing before a request is admitted to it; then that request, and still, done, once its requester has
// every token: until the lane's next
TEST(held_by_the_lane)
{
	const std::unique_ptr<SimulatedCluster> sim = cluster(4);
	const GroundTruth truth(*sim);
	sim->run_until(500000000ULL);
	CHECK(truth.held(truth.world()).request == 0);
	sim->run_until(60000000000ULL, [&] { return truth.held(truth.world()).request != 0; });
	CHECK(truth.held(truth.world()).request == 1 && !truth.held(truth.world()).done);
	sim->run_until(60000000000ULL, [&] { return sim->requester_of(1)->done(); });
	CHECK(sim->requester_of(1)->done(), "the request is not done in a minute");
	sim->run_until(sim->env.queue.now + 5000000000ULL);
	CHECK(truth.held(truth.world()).request == 1 && truth.held(truth.world()).done);
}

}	// namespace simulator
