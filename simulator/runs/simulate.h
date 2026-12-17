// simulate's parts: its options, a run built and judged, the faults a run is given, the model's
// scenarios and the runs with faults drawn from the seed.
#pragma once
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "simulator/judge/judge.h"

namespace simulator {

struct SimulateOptions {
	int G = 14, P = 16, R = 2, spares = 0, store = 3;
	int domain_size = 0;		// the nodes in domains (access switches) of this many in order (0: one)
	int requests = 1, n_gen = 16, prompt = 20;
	double stagger = 2;
	// the longest a run may take, and how long nothing happens before it is judged (0: from the run's facts,
	// run.cpp)
	double seconds = 0, settle = 0;
	double load_ms = 0, fetch_ms = 0;	// a shard loaded, fetched alone (0: WorldConfig's, world.h)
	protocol::Settings set;
	NetConfig net;
	WorldConfig host;
	uint64_t seed = 1, other = 0;
	std::vector<std::string> faults;
	std::vector<int> slow;
	bool verbose = false, twice = false, suite = false, each = false, judge = true, no_recompute = false, check_net = false;
	bool check_judge = false, odds = false;
	bool checks = true;		// the nodes' invariants checked after each event (--no-checks: not)
	std::string trace;		// the file the protocols' and clients' transitions go to (--trace; none: not traced)
	bool done_at_once = false;	// the clients say they have every token at once, not after the checks at the end
	int random = 0, first = 0;
	bool hard = false, longer = false, csever = false, deleg = false, prefill = false;
	bool chunks = false;		// a prompt in chunks of 64 (values of many pieces), half the seeds with datagrams lost
	bool oneway = false;		// half the cuts between two sets drawn are one way
	bool wipes = false;		// the restarts drawn wipe the node's storage
	std::set<std::string> given;	// the options given (a mode does not change them behind one's back)
};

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
	uint64_t clients = 0;		// the clients the requests had, all of them (a take-over: one more)
	uint64_t rows_remote = 0;	// steps whose rows of the tables came from another node (FakeCompute::rows_ns)
	double bytes = 0;		// delivered (a value's pieces are messages each)
	uint64_t redo = 0;		// steps a node made again with no fault in between (Judge::made: the model's NoRedo)
};

bool parse(SimulateOptions &o, const std::vector<std::string> &args);			// options.cpp
std::string describe(const SimulateOptions &o);						// ... the switches a run had
bool schedule(World *sim, const std::string &fault, double &last);		// faults.cpp
std::unique_ptr<World> build(const SimulateOptions &o, uint64_t seed, double *last_fault = nullptr, bool *bad = nullptr);	// run.cpp
RunResult run(const SimulateOptions &o, uint64_t seed, bool print);
int suite(const SimulateOptions &base);							// suite.cpp
int check_net();								// net_check.cpp
int check_judge();							// judge_check.cpp
SimulateOptions drawn(const SimulateOptions &base, int seed);					// random.cpp
int random_runs(const SimulateOptions &base);
int odds(const SimulateOptions &o);							// odds.cpp

}	// namespace simulator
