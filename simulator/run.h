// A run built, run to the end and judged.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "simulator/cluster/simulated_cluster.h"
#include "simulator/options.h"

namespace simulator {

struct RunResult {
	bool ok = false, done = false;
	std::vector<std::string> problems;
	std::map<uint32_t, std::vector<int32_t>> tokens;
	std::map<uint32_t, uint64_t> attempts;
	std::map<std::string, int> why;		// the recomputations' shards, by verdict
	double first = 0, total = 0, pause = 0, t_end = 0;
	int recomputations = 0, ended_broken = 0;
	int prompts_held_most = 0, prompts_held_most_stage0 = 0;	// the most requests a node had in their prompt at once
								// (at most prompts_at_once); of a node of stage 0
	uint64_t assigns = 0, moves = 0, refused = 0, delivered = 0, hash = 0;
	uint64_t coordinators = 0;		// the coordinators the requests had, all of them (a take-over: one more)
	uint64_t rows_remote = 0;	// steps whose rows of the tables came from another node (FakeCompute::rows_ns)
	double bytes = 0;		// delivered (a value's pieces are messages each)
};

// the cluster of a run of o with seed, its faults scheduled (last_fault: when the last is due; bad: one did not parse)
std::unique_ptr<SimulatedCluster> build(const SimulateOptions &o, uint64_t seed, double *last_fault = nullptr, bool *bad = nullptr);
RunResult run(const SimulateOptions &o, uint64_t seed, bool print);

}	// namespace simulator
