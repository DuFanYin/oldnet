// Tests of what the oracle says of a run (simulator/oracle/oracle.h) in which a shard is lost with few steps' values kept
// in memory: that the request goes on of the logs, no attempt begun; what it counts of it; that a request which can go
// on and does not is said to stand still; and nothing, where no request can be computed.
#include <format>
#include <memory>
#include <utility>

#include "simulator/oracle/oracle.h"
#include "simulator/run/build.h"
#include "simulator/run/run.h"
#include "tests/simulator/harness.h"

using namespace protocol;

namespace simulator {

namespace {

// the scenarios' cluster (simulator/scenarios/suite.cpp): 3 stages of 3 shards, 22 nodes, shard 4's nodes 4 and 13, each
// storage the three shards of its node's stage. Two steps' values kept in memory: with both nodes of shard 4 gone at
// 10 s, the node sent to it finds what its steps take in the logs alone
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

// The node sent to the shard replays its stage's log and goes on: no attempt is begun, so the oracle has none to judge,
// and makes no run again to check itself by
TEST(oracle_sees_no_attempt_where_the_logs_hold_the_values)
{
	const SimulateOptions o = shard_lost(-1);
	const std::unique_ptr<SimulatedCluster> sim = build(o, 1);
	int runs = 0;
	Oracle oracle(*sim, [&](int attempts) {
		runs++;
		return build(shard_lost(attempts), 1);
	});
	sim->watcher = &oracle;
	sim->run_until(90000000000ULL);
	CHECK(sim->requester_of(1)->done() && oracle.begun.empty() && runs == 0, std::format("{} attempts begun, {} runs", oracle.begun.size(), runs));
	CHECK(oracle.needless.empty() && oracle.disagree.empty() && oracle.again.empty() && oracle.stuck.empty());
}

// What it counts and judges nothing by. With no fault no node begins a step its log held already, and no KV cache is
// taken back. A shard lost: the node sent to it lets its KV cache go as it leaves its own shard, the one KV cache
// taken back, and begins again the steps its stage's log holds
TEST(oracle_counts_steps_of_a_log_and_kv_caches_taken_back)
{
	const auto counted = [](SimulateOptions o) {
		const std::unique_ptr<SimulatedCluster> sim = build(o, 1);
		Oracle oracle(*sim);
		sim->watcher = &oracle;
		sim->run_until(80000000000ULL, [&] { return sim->requester_of(1)->done(); });
		CHECK(sim->requester_of(1)->done() && sim->storages_emptied == 0);
		return std::pair{ oracle.replayed, oracle.taken_back };
	};
	SimulateOptions quiet = shard_lost(-1);
	quiet.faults.clear();
	CHECK(counted(quiet) == (std::pair<uint64_t, uint64_t>{ 0, 0 }));
	const auto [replayed, taken_back] = counted(shard_lost(-1));
	CHECK(replayed >= 5 && taken_back == 1, std::format("{} steps of a log, {} KV caches taken back", replayed, taken_back));
}

TEST(oracle_asks_progress_of_a_feasible_world_alone)
{
	// shard 4's one node left waits for a snapshot its compute side never gives (mute): the request stands still, and it
	// need not
	SimulateOptions o = shard_lost(-1);
	o.faults = { "kill:13@5", "mute:4@10" };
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
	CHECK(said.size() == 1 && said[0].find("it can go on to its last step, and has not gone on") != std::string::npos, said.empty() ? "nothing said" : said[0]);
	// every storage of shard 4's weights gone with them: nothing can be asked
	o.faults = { "kill:3-5,12-14,21@10" };
	CHECK(stuck().empty());
	CHECK(w.oracle.untrue.empty() && w.sim->nodes[4].machine.node->record(0).log_to.parts > 20);
}

}	// namespace simulator
