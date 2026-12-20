// simulate's options: a run's layout, network, device, made-up model, faults and checks, and the modes that run
// many (--suite, --random).
#pragma once
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "protocol/settings.h"
#include "simulator/cluster/config.h"

namespace simulator {

struct SimulateOptions {
	int G = 20, P = 16, replication = 2, spares = 1, store = 5;	// the target layout: 320 shards, 2 copies and a node
	int requests = 1, n_gen = 16, prompt = 20;
	double stagger = 2;
	double seconds = 0;		// the longest a run may take (0: from the run's facts, run.cpp)
	protocol::Settings set;
	NetConfig net;
	SimulationConfig host;
	uint64_t seed = 1, other = 0;
	std::vector<std::string> faults;
	std::vector<int> slow;
	bool verbose = false, twice = false, suite = false, each = false, oracle = true, no_recompute = false;
	bool checks = true;		// the nodes' invariants checked after each event (--no-checks: not)
	std::string trace;		// the file the protocols' and coordinators' transitions go to (--trace; none: not traced); with
					// --suite or --random a directory, a file in it for each scenario (by its id) or seed
	bool done_at_once = false;	// the coordinators say they have every token at once, not after the checks at the end
	int random = 0, first = 0;
	bool hard = false, longer = false, csever = false, deleg = false, prefill = false;
	bool chunks = false;		// a prompt in chunks of 64 (values of many pieces), half the seeds with datagrams lost
	bool oneway = false;		// half the cuts between two sets drawn are one way
	bool wipes = false;		// the restarts drawn wipe the node's storage
	std::set<std::string> given;	// the options given (a mode does not change them behind one's back)
};

bool parse(SimulateOptions &o, const std::vector<std::string> &args);	// false: not options (said on stderr)
std::string describe(const SimulateOptions &o);				// the switches a run had

}	// namespace simulator
