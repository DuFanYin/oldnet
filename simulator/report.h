// What a run found, and how it is told: its result line and the counts behind it.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "simulator/oracle/oracle.h"

namespace simulator {

struct RunResult {
	bool ok = false, done = false;
	std::vector<std::string> problems;
	std::map<uint32_t, std::vector<int32_t>> tokens;
	std::map<uint32_t, uint64_t> attempts;
	std::map<std::string, int> why;		// the recomputations' shards, by verdict
	double first = 0, total = 0, pause = 0, t_end = 0;
	int recomputations = 0, ended_broken = 0;
	int prompts_held_most = 0, prompts_held_most_stage0 = 0;	// the most requests a node had in their prompt at once; of stage 0
	uint64_t assigns = 0, moves = 0, refused = 0, delivered = 0, hash = 0;
	uint64_t coordinators = 0;	// the requests' coordinators, all of them (a take-over: one more)
	uint64_t rows_remote = 0;	// steps whose rows of the tables came from another node
	double bytes = 0;		// delivered
};

// the run's counts and its line of results (simulation-result: ...), on stdout
void report(const SimulatedCluster &sim, const Oracle &oracle, const RunResult &r, int requests, uint64_t seed);

}	// namespace simulator
