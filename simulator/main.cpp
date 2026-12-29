// simulate: runs the protocol of all nodes and requesters in one process and in virtual time, on a made-up model,
// network and storage, with faults. The same seed gives the same run.
//
//   simulate [options] [--fault SPEC]...   one run; prints a line "simulation-result: key=value ..."
//   simulate --suite                       the scenarios, each with its prediction, and the checks broken on purpose
//   simulate --random N [--first SEED] [--hard] [--long] [--prefill] [--chunks] [--each]
//                                          N runs with faults drawn from the seeds
//
// run/options.cpp lists the options, cluster/faults.h the faults, oracle/oracle.cpp (Oracle::verify) the checks.
#include <cstdio>
#include <expected>
#include <format>
#include <fstream>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "simulator/run/options.h"
#include "simulator/run/run.h"
#include "simulator/scenarios/random.h"
#include "simulator/scenarios/suite.h"

using namespace simulator;

// Runs once, then again as --twice (the same seed) and --other-seed ask. True: the run passed and each repeat matched
// it.
static bool run_and_repeat(const SimulateOptions &options)
{
	const RunResult result = run_and_print(options, options.seed);
	bool is_ok = result.is_ok;
	// The events file is of the run that is asked for, not of the runs it is held against.
	SimulateOptions again = options;
	again.events.clear();
	if (options.is_run_twice) {
		const bool is_same = run(again, options.seed).hash == result.hash;
		std::println("again with the same seed: {}", is_same ? "the same events" : "DIFFERENT events");
		is_ok = is_ok && is_same;
	}
	if (options.other_seed) {
		const RunResult other = run(again, options.other_seed);
		const bool is_same = other.is_ok && other.tokens == result.tokens;
		std::println("again with seed {}: {}", options.other_seed,
			is_same ? "the same tokens" : "DIFFERENT tokens or problems");
		is_ok = is_ok && is_same;
	}
	return is_ok;
}

int main(int argc, char **argv)
try {
	SimulateOptions options;
	const std::vector<std::string> args(argv + 1, argv + argc);
	if (const std::expected<void, std::string> parsed = parse(options, args); !parsed) {
		std::println(stderr, "{}", parsed.error());
		return 2;
	}
	// The events file holds the events of this program's runs, one after another: it starts empty.
	if (!options.events.empty() && !std::ofstream(options.events, std::ios::trunc))
		throw std::runtime_error(std::format("--events {}: cannot be written", options.events));
	if (options.suite)
		return run_suite(options);
	if (options.random)
		return run_random_seeds(options);
	return run_and_repeat(options) ? 0 : 1;
} catch (const std::exception &error) {
	std::println(stderr, "{}", error.what());
	return 1;
}
