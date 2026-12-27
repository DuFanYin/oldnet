// Tests of the faults that a seed draws (simulator/scenarios/random.h). The same seed gives the same faults, and each
// one parses. Those anywhere are spread evenly over the run and past its end, and those aimed reach every decision.
// Whatever falls, the nodes that are left can compute a request.
#include <algorithm>
#include <cstdio>
#include <format>
#include <map>
#include <string>
#include <vector>

#include "simulator/cluster/faults.h"
#include "simulator/run/build.h"
#include "simulator/run/run.h"
#include "simulator/scenarios/random.h"
#include "tests/simulator/harness.h"

using namespace protocol;

namespace simulator {

TEST(random_faults_cover_the_run_and_every_decision)
{
	std::map<std::string, int> aimed, kinds;
	// Of the faults anywhere: the share of the run's tokens they fall after (above 1: after its end).
	std::vector<double> shares;
	int with_two_requests = 0, with_a_waiting_request = 0;
	for (int seed = 1; seed <= 400; seed++) {
		const SimulateOptions options = random_options({}, seed);
		CHECK(options.faults == random_options({}, seed).faults && !options.faults.empty());
		with_two_requests += options.requests == 2;
		with_a_waiting_request += options.requests == 2 && options.every >= 0;
		const std::unique_ptr<SimulatedCluster> sim = build(options, options.seed);
		for (const std::string &fault : options.faults) {
			CHECK(schedule_fault(sim.get(), fault), fault);
			kinds[fault.substr(0, fault.find(':'))]++;
			const std::string time = fault.substr(fault.find('@') + 1);
			if (int token = 0; sscanf(time.c_str(), "after-token#%d", &token) == 1)
				shares.push_back((double)token / (options.requests * options.n_gen));
			else
				aimed[time.substr(0, time.find_first_of("#+"))]++;
		}
	}
	// Each quarter has the mean number, give or take half. (Causes of aimed faults count too, and fall before the
	// end.)
	int quarter[4] = {};
	for (double share : shares)
		quarter[std::min(3, (int)(share * 4))]++;
	const int mean = (int)shares.size() / 4;
	for (int index = 0; index < 4; index++)
		CHECK(std::abs(quarter[index] - mean) < mean / 2,
			std::format("{} of {} in quarter {}", quarter[index], shares.size(), index));
	// Every moment occurs except a token's, which is the run's clock.
	CHECK(aimed.size() == 7, std::format("{} moments", aimed.size()));
	for (const auto &[moment, count] : aimed)
		CHECK(count >= 10, std::format("{}: {} times", moment, count));
	for (const char *kind : { "kill", "restart", "wipe", "stop", "freeze", "cut", "oneway", "killrand" })
		CHECK(kinds[kind] >= 10, std::format("{}: {} times", kind, kinds[kind]));
	CHECK(with_two_requests > 160 && with_two_requests < 290 && with_a_waiting_request > 40,
		std::format("two requests {}, one waiting for the other's lane {}", with_two_requests,
			with_a_waiting_request));
}

TEST(random_faults_leave_enough_nodes_for_a_request)
{
	int fewest = 0;
	for (int seed = 1; seed <= 12; seed++) {
		SimulateOptions base;
		base.G = 2, base.P = 1, base.replication = 5, base.extra_nodes = 1, base.shards_per_node = 1,
		base.n_gen = 12;
		base.given = { "stages", "shards-per-stage", "replication", "extra-nodes", "shards-per-node", "n-gen",
			"mem-mb" };
		SimulateOptions options = random_options(base, seed);
		options.faults.push_back("killrand:1/feasible@after-token#6+0.5");
		const RunResult result = run(options, options.seed);
		CHECK(result.is_feasible && result.extra_node_count >= 0,
			std::format("seed {}: {} nodes more than the fewest", seed, result.extra_node_count));
		fewest += result.extra_node_count == 0;
	}
	CHECK(fewest >= 6, std::format("as few as can do in {} of 12", fewest));
}

}  // namespace simulator
