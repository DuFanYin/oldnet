// The options of simulate.
#pragma once
#include <algorithm>
#include <cstdint>
#include <expected>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "device/spec.h"
#include "planning/model_data.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "simulator/network/network.h"
#include "simulator/node/environment.h"

namespace simulator {

struct SimulateOptions {
	using Target = protocol::TargetLayout;

	// ---- the layout
	int G = Target::G;
	int P = Target::P;
	int replication = Target::replication;
	int extra_nodes = Target::extra_nodes;
	int shards_per_node = Target::shards_per_node;

	// ---- the requests
	int requests = 1;
	int n_gen = 16;
	int prompt = 20;
	double first_start_s = 1;       // the first request starts
	double gap_after_done_s = 2;    // each next one starts this long after the one before is done
	double gap_after_start_s = -1;  // 0 or more: this long after the one before started instead, done or not
	// One requester asks all of them. It gives up a request that is not done when it asks the next.
	bool one_requester = false;
	int requesters() const { return one_requester ? std::min(requests, 1) : requests; }

	// ---- the network and the devices
	NetworkConfig network;
	// The nominal device (memory 0: not checked).
	device::DeviceSpec device = device::make_duo256m();
	std::vector<std::string> kinds;  // --kind, each as given (device/kinds.h)
	std::vector<int> slow_nodes;     // --slow (slow_node_times, run_facts.cpp)

	// ---- the settings and the model
	protocol::Settings settings;
	SimulationConfig config;
	// --model-data FILE: the planning's data of the model on this layout, as model-info --model-data writes it.
	// With it, a run whose plan does not fit its nodes is refused.
	std::shared_ptr<const planning::ModelData> model_data;

	// ---- the run
	uint64_t seed = 1;
	double time_limit_s = 0;  // the longest the run may take (0: latest_end_at)
	std::vector<std::string> faults;
	bool is_run_twice = false;  // --twice: again with the same seed, which must give the same events
	uint64_t other_seed = 0;    // again with this seed, which must give the same tokens (0: do not)

	// ---- the modes that run many
	bool suite = false;
	std::string only;                   // --suite: the scenarios whose names begin with this (empty: all)
	int random = 0;                     // --random N: N runs with random faults
	int first_seed = 0;                 // the first of their seeds
	bool prints_long_pauses = false;    // --each
	bool has_harsh_conditions = false;  // --hard: more loss and jitter, and two slow nodes
	bool is_longer_run = false;         // --long: more tokens and more faults
	bool has_long_prompt = false;       // --prefill: a prompt of 256 tokens
	// --chunks: the same prompt in chunks of 64 tokens, whose values have many pieces. Half the seeds lose
	// datagrams (with --hard, all of them).
	bool has_long_chunks = false;

	// ---- what is printed of the run
	bool verbose = false;
	bool account = false;  // account.h
	// --account-node N FROM TO: with --account, node N's datagrams between second FROM and second TO.
	int account_node = protocol::no_node;
	double account_from = 0;
	double account_to = 0;
	bool roster_convergence = false;  // roster_convergence.h
	bool liveness_ages = false;       // liveness_ages.h
	std::string events;               // the file for the events of the runs (base/record.h), one run after another
	// The protocol's own work is counted and printed. If it takes more than this percentage of a device's core on
	// average, that is a problem (0: only printed; below 0: not counted).
	double protocol_cost = -1;
	// Each kind of input must be charged within this percentage of the instructions counted for it
	// (check_charged_work; below 0: not checked). The work is counted and printed then too.
	double charged_within = -1;
	bool counts_work() const { return protocol_cost >= 0 || charged_within >= 0; }

	// ---- what was given
	std::set<std::string> given;    // by name, "set NAME" for a setting; a mode does not overrule them
	std::vector<std::string> args;  // in order, for the run event's command
};

// Of the scenarios and of most tests: 3 stages of 3 shards, two nodes on each shard and four more (22 nodes), and three
// shards in each storage.
void use_small_layout(SimulateOptions &options, int n_gen = 40);
SimulateOptions small_layout(int n_gen = 40);

// Adds these arguments to the options. The error says which one is not valid, and why.
[[nodiscard]] std::expected<void, std::string> parse(SimulateOptions &options, const std::vector<std::string> &args);
std::string describe(const SimulateOptions &options);

}  // namespace simulator
