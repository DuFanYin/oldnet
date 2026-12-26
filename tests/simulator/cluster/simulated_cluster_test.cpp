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
	// (stopped between two tokens, the next asked for by then: that one is given it while it is stopped)
	const std::unique_ptr<SimulatedCluster> sim = build(asked("stop:r0@10.5-12.5", false), 1);
	const Requester &q = *sim->requester_of(1);
	sim->run_until(s_ns(10.5));
	const size_t had = q.tokens().out().size();
	CHECK(had > 2 && sim->alive(22) && !sim->running(22));
	sim->run_until(s_ns(12.4));
	CHECK(q.tokens().out().size() == had && !sim->requester(22).held.empty());
	sim->run_until(s_ns(16.5));	// (shorter than a timeout: its request goes on)
	CHECK(sim->running(22) && sim->requester(22).held.empty() && q.tokens().out().size() > had + 1 && sim->moments.times(Decision::begin) == 1);
}

// A requester cut off with fewer nodes than it counts on (min(nodes_said, S): 9; 8 of 22 with it): those write its request,
// and it is not taken as accepted for that. Once the cut heals, enough have written it, and it is done
TEST(requester_accepted_by_as_many_as_it_counts_on)
{
	const std::unique_ptr<SimulatedCluster> sim = build(asked("cut:0-7,r0@0.5-20", false), 1);
	const Requester &q = *sim->requester_of(1);
	sim->run_until(s_ns(19));
	int wrote = 0;
	for (const SimulatedNode &n : sim->nodes)
		wrote += n.machine.node->requests().said(q.request_id.requester) == RequestSaid{ q.request_id, 0 };
	CHECK(q.request_id && wrote == 8 && !q.accepted() && q.tokens().out().empty(), std::format("{} wrote it", wrote));
	sim->run_until(s_ns(80), [&] { return q.done(); });
	CHECK(q.accepted() && q.done());
}

// One requester asks a second request once it has every token of the first: at the same endpoint, by a number past
// those it said
TEST(requester_asks_another)
{
	SimulateOptions o;
	o.G = 2, o.P = 1, o.replication = 2, o.spares = 1, o.store = 2, o.n_gen = 4;
	o.requests = 2, o.one_requester = true;
	const std::unique_ptr<SimulatedCluster> sim = build(o, 1);
	const int x = sim->env.layout.N;
	CHECK(sim->requesters.size() == 1 && sim->net.endpoints() == x + 1);
	sim->run_until(s_ns(120), [&] { return sim->requester_of(2)->done(); });
	// (having every token of the first it said number 2)
	CHECK(sim->requester_of(1)->request_id == (RequestId{ x, 1 }) && sim->requester_of(2)->request_id == (RequestId{ x, 3 }));
	CHECK(sim->env.request_no({ x, 3 }) == 2 && sim->env.request_no({ x, 2 }) == 0);
	for (const uint32_t k : { 1u, 2u })
		CHECK(sim->requester_of(k)->tokens().out() == sim->env.refs.at(k).tokens && !sim->given_up(k), std::format("request {}", k));
	CHECK(sim->requester_of(2)->started() >= sim->requester_of(1)->tokens().came_at().back() + s_ns(o.stagger) && sim->moments.times(Decision::begin) == 2);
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

// A requester gone for good in the midst of its request: nothing goes by it. The nodes compute the request to its last
// token, keep it, and go on to the next one's; of the one nobody will say that it ended the oracle asks nothing
TEST(requester_gone)
{
	const SimulateOptions o = asked("kill:r0@10", true);
	const std::unique_ptr<SimulatedCluster> sim = build(o, 1);
	Oracle oracle(*sim, recovery_of(o, sim->env.layout, sim->env.set), rates_of(o, sim->env.layout, sim->env.set));
	sim->watcher = &oracle;
	sim->run_until(s_ns(100));
	CHECK(!sim->alive(22) && sim->requester_of(2)->done() && !sim->requester_of(1)->done());
	CHECK(sim->moments.times(Decision::begin) == 2 && sim->moments.times(Decision::evict) == 0);
	CHECK(oracle.let_go().empty() && oracle.verify().problems.empty());
	const RequestId first = sim->requester_of(1)->request_id;
	for (const SimulatedNode &n : sim->nodes)
		CHECK(n.machine.node->requests().computed(first) && !oracle.truth.known(2, { n.machine.id }), std::format("node {}", n.machine.id));
}

}	// namespace simulator
