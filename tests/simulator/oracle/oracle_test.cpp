// Tests of what the oracle says of a run (simulator/oracle/oracle.h) in which a shard is lost and its request has to be
// computed again: that it was, and needed to be, by the oracle's check of itself too; that it was not, while it could be;
// and nothing, where no request can be computed.
#include <format>
#include <memory>

#include "simulator/oracle/oracle.h"
#include "simulator/run/build.h"
#include "simulator/run/run.h"
#include "tests/simulator/harness.h"

using namespace protocol;

namespace simulator {

namespace {

// the scenarios' cluster (simulator/scenarios/suite.cpp): 3 stages of 3 shards, 22 nodes, shard 4's nodes 4 and 13, each
// storage the three shards of its node's stage. Two steps' values kept: with both nodes of shard 4 gone at 10 s, a node
// given to it gets no further than the attempt's start
SimulateOptions shard_lost(int attempts_most)
{
	SimulateOptions o;
	o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3, o.n_gen = 40;
	o.set.retention_steps = 2;
	o.set.attempts_most = attempts_most;
	o.faults = { "kill:4,13@10" };
	return o;
}

}	// namespace

TEST(oracle_checks_itself)
{
	const SimulateOptions o = shard_lost(-1);
	const std::unique_ptr<SimulatedCluster> sim = build(o, 1);
	int runs = 0;
	Oracle oracle(*sim, [&](int attempts) {
		runs++;
		CHECK(attempts == 0);
		return build(shard_lost(attempts), 1);
	});
	sim->watcher = &oracle;
	sim->run_until(60000000000ULL);
	CHECK(oracle.begun[1] == 1 && runs == 1, std::format("attempt {}, {} runs", oracle.begun[1], runs));
	CHECK(oracle.needless.empty() && oracle.disagree.empty() && oracle.again.empty() && oracle.stuck.empty());
}

TEST(oracle_asks_progress_of_a_feasible_world_alone)
{
	// never computed again: the request stands still, and it need not
	SimulateOptions o = shard_lost(0);
	const uint64_t by = 10000000000ULL + GroundTruth(*build(o, 1)).repaired_by();
	auto stuck = [&] {
		const std::unique_ptr<SimulatedCluster> sim = build(o, 1);
		Oracle oracle(*sim);
		sim->watcher = &oracle;
		sim->run_until(2 * by);
		CHECK(oracle.begun.empty() && !sim->requester_of(1)->done());
		return oracle.stuck;
	};
	const std::vector<std::string> said = stuck();
	CHECK(said.size() == 1 && said[0].find("it cannot go on, and is not computed again") != std::string::npos, said.empty() ? "nothing said" : said[0]);
	// every storage of shard 4's weights gone with them: nothing can be asked
	o.faults = { "kill:3-5,12-14,21@10" };
	CHECK(stuck().empty());
}

}	// namespace simulator
