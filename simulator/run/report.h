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
	std::map<uint32_t, std::vector<int32_t>> tokens;	// by request: its requester's
	std::map<uint32_t, uint32_t> attempts;			// by request: the greatest attempt begun (0: computed once)
	// of the requests, at the most: from its start to its first token, to its last, the longest between two tokens; s
	double first = 0, total = 0, pause = 0, t_end = 0;
	double made = 0;					// when the last token of the last request was made; s of the run
	uint32_t recomputations = 0;				// attempts begun after the first, of every request
	uint64_t needless = 0;					// ... that were not needed (Oracle::needless): no problem, a cost
	size_t wrong = 0;					// steps and tokens (Oracle::Verdict)
	uint64_t moves = 0, take_overs = 0, admissions = 0, delivered = 0, hash = 0;
	uint64_t checkpoints_completed = 0;			// of every request (Node::Counts)
	uint64_t rows_remote = 0;				// steps whose rows of the tables came from another node
	uint64_t replayed = 0, taken_back = 0;			// steps begun of a node's own log; KV caches taken back (Oracle)
	uint64_t emptied = 0;					// storages emptied as their process asked (SimulatedCluster::storages_emptied)
	uint64_t steps_held_back = 0;				// steps begun later for a node's storage (Node::Counts)
	int steps_unwritten = 0;				// the most steps of values a node held for its storage to write
	double bytes = 0;					// delivered
	bool feasible = false;					// a request can be computed by the nodes left (SimulatedCluster::feasible) ...
	int spare = 0;						// ... how many more than the fewest it takes
};

// what the nodes' storages, machines and compute sides counted, every node's over its lives
struct PartCounts {
	uint64_t checkpoints_lost = 0, checkpoints_refused = 0, read_back_ns = 0, incarnations_learnt = 0, storage_waited_ns = 0;
	uint64_t rows_remote = 0, forgotten_answers = 0;
};
PartCounts part_counts(const SimulatedCluster &sim);

// the run's counts and its line of results (simulation-result: ...), on stdout
void report(const SimulatedCluster &sim, const Oracle &oracle, const RunResult &r, int requests, uint64_t seed);

}	// namespace simulator
