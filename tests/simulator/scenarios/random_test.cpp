// Tests of the faults a seed draws (simulator/scenarios/random.h): the same again for the same seed, each one the
// simulator takes, those anywhere even over the run and past its end, those aimed at every decision; and that however
// they fall, a request can be computed by what is left.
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

TEST(random_faults_drawn)
{
	std::map<std::string, int> aimed, kinds;
	std::vector<double> when;	// of those anywhere: the share of the run's tokens it falls after (past 1: after its end)
	int two = 0, wait = 0;
	for (int seed = 1; seed <= 400; seed++) {
		const SimulateOptions o = drawn({}, seed);
		CHECK(o.faults == drawn({}, seed).faults && !o.faults.empty());
		two += o.requests == 2;
		wait += o.requests == 2 && o.every >= 0 && o.set.requests_at_once == 1;
		const std::unique_ptr<SimulatedCluster> sim = build(o, o.seed);
		for (const std::string &f : o.faults) {
			CHECK(schedule(sim.get(), f), f);
			kinds[f.substr(0, f.find(':'))]++;
			const std::string at = f.substr(f.find('@') + 1);
			if (int k = 0; sscanf(at.c_str(), "after-token#%d", &k) == 1)
				when.push_back((double)k / (o.requests * o.n_gen));
			else
				aimed[at.substr(0, at.find_first_of("#+"))]++;
		}
	}
	// as many in each quarter of the run, within a half: what is to bring a decision about comes before its end
	int quarter[4] = {};
	for (double w : when)
		quarter[std::min(3, (int)(w * 4))]++;
	const int mean = (int)when.size() / 4;
	for (int q = 0; q < 4; q++)
		CHECK(std::abs(quarter[q] - mean) < mean / 2, std::format("{} of {} in quarter {}", quarter[q], when.size(), q));
	// every moment there is but a token's, which is the run's clock
	CHECK(aimed.size() == 18, std::format("{} moments", aimed.size()));
	for (const auto &[m, n] : aimed)
		CHECK(n >= 10, std::format("{}: {} times", m, n));
	for (const char *k : { "kill", "restart", "wipe", "stop", "freeze", "cut", "oneway", "killrand" })
		CHECK(kinds[k] >= 10, std::format("{}: {} times", k, kinds[k]));
	CHECK(two > 120 && two < 240 && wait > 40, std::format("two requests {}, one waiting for the other's lane {}", two, wait));
}

TEST(random_faults_leave_a_request_possible)
{
	int fewest = 0;
	for (int seed = 1; seed <= 12; seed++) {
		SimulateOptions base;
		base.G = 2, base.P = 1, base.replication = 5, base.spares = 1, base.store = 1, base.n_gen = 12;
		base.given = { "stages", "P", "replication", "spares", "store", "n-gen", "mem-mb" };
		SimulateOptions o = drawn(base, seed);
		o.faults.push_back("killrand:1/feasible@after-token#6+0.5");
		const RunResult r = run(o, o.seed, false);
		CHECK(r.feasible && r.spare >= 0, std::format("seed {}: {} nodes more than the fewest", seed, r.spare));
		fewest += r.spare == 0;
	}
	CHECK(fewest >= 6, std::format("as few as can do in {} of 12", fewest));
}

}	// namespace simulator
