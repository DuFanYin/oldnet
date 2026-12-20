// simulate: the nodes' protocols of a run in one process with their devices' coordinators, the requesters, made-up
// compute, a made-up network, virtual time and faults. The same seed gives the same run.
//
//   simulate [options] [--fault SPEC]...   one run; a line of key=value pairs, "simulation-result: ..."
//   simulate --suite                       the scenarios, each with its prediction, and the checks broken on purpose
//   simulate --random N [--first SEED] [--hard] [--long] [--csever] [--deleg] [--prefill] [--oneway] [--wipes] [--each]
//                                          N runs with faults drawn from the seeds
//
// docs/simulation/running.md lists the options; faults.cpp the faults; oracle/invariants.cpp (Oracle::verify) the checks.
#include <cstdio>
#include <print>
#include <stdexcept>

#include "simulator/options.h"
#include "simulator/run.h"
#include "simulator/scenarios/random.h"
#include "simulator/scenarios/suite.h"

using namespace protocol;

using namespace simulator;

int main(int argc, char **argv)
try {
	SimulateOptions o;
	if (!parse(o, std::vector<std::string>(argv + 1, argv + argc)))
		return 2;
	if (o.suite)
		return suite(o);
	if (o.random)
		return random_runs(o);
	RunResult r = run(o, o.seed, true);
	bool ok = r.ok;
	SimulateOptions again = o;	// a run again, to compare: not traced
	again.trace.clear();
	if (o.twice) {
		const RunResult r2 = run(again, o.seed, false);
		const bool same = r2.hash == r.hash;
		std::println("again with the same seed: {}", same ? "the same events" : "DIFFERENT events");
		ok = ok && same;
	}
	if (o.other) {
		const RunResult r2 = run(again, o.other, false);
		const bool same = r2.tokens == r.tokens && r2.ok;
		std::println("again with seed {}: {}", o.other, same ? "the same tokens" : "DIFFERENT tokens or problems");
		ok = ok && same;
	}
	return ok ? 0 : 1;
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 1;
}
