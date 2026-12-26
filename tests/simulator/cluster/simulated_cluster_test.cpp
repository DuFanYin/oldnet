// Tests of the cluster (simulator/cluster/simulated_cluster.h). Whether a request can be computed by the nodes there are,
// as their storages hold the weights and tables. A requester that stops or goes away, and what the oracle asks
// then: one stopped takes nothing until it runs again, and then all that came; of one gone no end is asked, but that once
// its lane is another's the nodes keep nothing of its request.
#include <format>
#include <memory>
#include <set>

#include "simulator/oracle/ground_truth.h"
#include "simulator/oracle/oracle.h"
#include "simulator/run/build.h"
#include "simulator/run/run.h"
#include "tests/simulator/harness.h"

using namespace protocol;

namespace simulator {

namespace {

// 3 stages of 3 shards, 22 nodes, one lane; a request at 1 s, and with `two` another at 6 s
SimulateOptions asked(const char *fault, bool two)
{
	SimulateOptions o;
	o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3, o.n_gen = 20;
	o.requests = two ? 2 : 1;
	o.every = two ? 5 : -1;
	o.faults = { fault };
	return o;
}

}	// namespace

// Two stages of one shard, three nodes each (0, 2, 4 and 1, 3, 5), each storage its node's own shard. A request takes
// two nodes, one a shard. Nodes 1 and 3 killed and node 5 stopped meanwhile, one of shard 0's goes to shard 1 and pulls
// its weights of node 5, back, whose storage alone has them
TEST(feasible_by_what_the_storages_hold)
{
	SimulateOptions o;
	o.G = 2, o.P = 1, o.replication = 3, o.spares = 0, o.store = 1, o.n_gen = 60;
	o.faults = { "stop:5@10-30" };
	const std::unique_ptr<SimulatedCluster> sim = build(o, 1);
	const GroundTruth truth(*sim);
	sim->run_until(10000000000ULL);
	CHECK(sim->there() == (std::set<int>{ 0, 1, 2, 3, 4, 5 }) && sim->feasible(sim->there()));
	CHECK(sim->feasible({ 0, 5 }));					// as few as can do
	CHECK(!sim->feasible({ 0, 2 }));				// as many, and shard 1 on none of them
	CHECK(!sim->feasible({ 0, 2, 4 }) && sim->unstored({ 0, 2, 4 }) == 1);	// enough of them, and shard 1 in no storage
	sim->power_off(1);
	sim->power_off(3);
	CHECK(sim->there() == (std::set<int>{ 0, 2, 4, 5 }));
	sim->run_until(80000000000ULL);
	int moved = -1;
	for (int x : { 0, 2, 4 })
		if (truth.on_shard(x) == 1)
			moved = x;
	CHECK(moved >= 0, "no node went to shard 1");
	// the last copy of shard 1 is one that was pulled, by a node the layout has on shard 0: three nodes can do
	sim->power_off(5);
	CHECK(sim->there() == (std::set<int>{ 0, 2, 4 }) && sim->feasible(sim->there()));
	// the last copy of shard 0 is with that node, which has left the shard: three nodes can do, node 3 back among them
	sim->restart(3);
	CHECK(sim->feasible({ moved, 3, 5 }));
	// ... and the same with no tables in its storage, which stage 0 reads: they cannot, though every shard is stored
	sim->nodes[(size_t)moved].store.tables.clear();
	CHECK(!sim->feasible({ moved, 3, 5 }) && sim->unstored({ moved, 3, 5 }) == 0);
	CHECK(sim->feasible(sim->there()));				// (the others of shard 0 hold them)
}

TEST(requester_stopped)
{
	const std::unique_ptr<SimulatedCluster> sim = build(asked("stop:r0@10-12", false), 1);
	const Requester &q = *sim->requester_of(1);
	sim->run_until(s_ns(10));
	const size_t had = q.tokens().out().size();
	CHECK(had > 2 && sim->alive(22) && !sim->running(22));
	sim->run_until(s_ns(11.9));
	CHECK(q.tokens().out().size() == had && !sim->requester(22).held.empty());
	sim->run_until(s_ns(16));	// (shorter than a timeout: its request goes on)
	CHECK(sim->running(22) && sim->requester(22).held.empty() && q.tokens().out().size() > had + 1 && sim->counts().admissions == 1);
}

// One requester asks a second request once it has every token of the first: at the same endpoint, by its next number
TEST(requester_asks_another)
{
	SimulateOptions o;
	o.G = 2, o.P = 1, o.replication = 2, o.spares = 1, o.store = 2, o.n_gen = 4;
	o.requests = 2, o.one_requester = true;
	const std::unique_ptr<SimulatedCluster> sim = build(o, 1);
	const int x = sim->env.layout.N;
	CHECK(sim->requesters.size() == 1 && sim->net.endpoints() == x + 1);
	CHECK(sim->requester_of(1)->request_id == (RequestId{ x, 1 }) && sim->requester_of(2)->request_id == (RequestId{ x, 2 }));
	CHECK(sim->env.request_no({ x, 2 }) == 2 && sim->env.request_no({ x, 3 }) == 0);
	sim->run_until(s_ns(120), [&] { return sim->requester_of(2)->done(); });
	for (const uint32_t k : { 1u, 2u })
		CHECK(sim->requester_of(k)->tokens().out() == sim->env.refs.at(k).tokens && !sim->given_up(k), std::format("request {}", k));
	CHECK(sim->requester_of(2)->started() >= sim->requester_of(1)->tokens().came_at().back() + s_ns(o.stagger) && sim->counts().admissions == 2);
}

// ... or before: the first is given up. No token of it comes to anyone from then on, and what is sent goes to the
// process that asks the second
TEST(requester_gives_one_up_for_another)
{
	SimulateOptions o;
	o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3, o.n_gen = 20;
	o.requests = 2, o.one_requester = true, o.every = 8;
	const std::unique_ptr<SimulatedCluster> sim = build(o, 1);
	sim->run_until(s_ns(8.9));
	const size_t had = sim->requester_of(1)->tokens().out().size();
	CHECK(had > 0 && had < 20 && !sim->given_up(1) && !sim->requester_of(2)->on());
	sim->run_until(s_ns(30));
	CHECK(sim->given_up(1) && !sim->given_up(2) && sim->requester_of(2)->on() && sim->requester(22).asks == 1);
	CHECK(sim->requester_of(1)->tokens().out().size() <= had + 1);
}

TEST(requester_gone)
{
	const SimulateOptions o = asked("kill:r0@10", true);
	const std::unique_ptr<SimulatedCluster> sim = build(o, 1);
	uint64_t evicted = 0;
	sim->moments.at(Decision::evict, true, 1, [&](const Moment &) { evicted = sim->env.queue.now; });
	Oracle oracle(*sim, recovery_of(o, sim->env.layout, sim->env.set));
	sim->watcher = &oracle;
	for (double t = 10; !evicted && t < 30; t += 0.01)
		sim->run_until(s_ns(t));
	CHECK(!sim->alive(22) && sim->alive(23) && evicted > s_ns(14));
	// the coordinator alone knows of it yet: the nodes still have the first request's KV caches, and that is said
	const std::vector<std::string> kept = oracle.let_go();
	CHECK(!kept.empty() && kept.front().find("request 1") != std::string::npos);
	sim->run_until(s_ns(80));
	CHECK(sim->requester_of(2)->done() && !sim->requester_of(1)->done() && sim->counts().admissions == 2);
	CHECK(oracle.let_go().empty() && oracle.verify().problems.empty());
}

}	// namespace simulator
