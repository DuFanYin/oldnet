// Tests of a requester that stops or goes away (simulator/cluster/simulated_cluster.h), and of what the oracle asks
// then: one stopped takes nothing until it runs again, and then all that came; of one gone no end is asked, but that once
// its lane is another's the nodes keep nothing of its request.
#include <memory>

#include "simulator/oracle/oracle.h"
#include "simulator/run.h"
#include "tests/simulator/harness.h"

using namespace protocol;

namespace simulator {

namespace {

// 3 stages of 3 shards, 22 nodes, one lane; a request at 1 s, and with `two` another at 6 s
std::unique_ptr<SimulatedCluster> asked(const char *fault, bool two)
{
	SimulateOptions o;
	o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3, o.n_gen = 20;
	o.requests = two ? 2 : 1;
	o.every = two ? 5 : -1;
	o.faults = { fault };
	return build(o, 1);
}

}	// namespace

TEST(requester_stopped)
{
	const std::unique_ptr<SimulatedCluster> sim = asked("stop:r0@10-12", false);
	const Requester &q = *sim->requester_of(1);
	sim->run_until(s_ns(10));
	const size_t had = q.tokens().out().size();
	CHECK(had > 2 && sim->alive(22) && !sim->running(22));
	sim->run_until(s_ns(11.9));
	CHECK(q.tokens().out().size() == had && !sim->requester(22).held.empty());
	sim->run_until(s_ns(16));	// (shorter than a timeout: its request goes on)
	CHECK(sim->running(22) && sim->requester(22).held.empty() && q.tokens().out().size() > had + 1 && sim->counts().admissions == 1);
}

TEST(requester_gone)
{
	const std::unique_ptr<SimulatedCluster> sim = asked("kill:r0@10", true);
	uint64_t evicted = 0;
	sim->moments.at(Decision::evict, true, 1, [&](const Moment &) { evicted = sim->world.queue.now; });
	Oracle oracle(*sim);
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
