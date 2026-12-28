// The options of simulate: the layout, network, devices, model, faults and checks of a run, and the modes that run many
// (--suite, --random).
#pragma once
#include <algorithm>
#include <cstdint>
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
	double first_start_s = 1;       // when the first request starts, in seconds
	double gap_after_done_s = 2;    // each next one starts this long after the one before is done
	double gap_after_start_s = -1;  // 0 or more: this long after the one before started instead, done or not
	// One requester asks all of them. It gives up a request that is not done when it asks the next.
	bool one_requester = false;
	int requesters() const { return one_requester ? std::min(requests, 1) : requests; }

	// ---- the network and the devices
	NetworkConfig network;
	// The nodes' device, but for nodes of another kind (memory 0: not checked).
	device::DeviceSpec device = device::make_duo256m();
	// --kind, each as given: these nodes are of a device kind with that name (device/kinds.h).
	std::vector<std::string> kinds;
	std::vector<int> slow_nodes;  // --slow N: node N's memory and CPU take three times as long

	// ---- the settings and the model
	protocol::Settings settings;
	SimulationConfig config;
	// --model-data FILE: the planning's data of the model on this layout, as model-info --model-data writes it
	// (planning/model_data.h). With it, a run whose plan does not fit its nodes is refused, as a real node refuses
	// it (plan_of).
	std::shared_ptr<const planning::ModelData> model_data;

	// ---- the run
	uint64_t seed = 1;
	double time_limit_s = 0;  // the longest the run may take (0: latest_end_at)
	std::vector<std::string> faults;
	bool is_run_twice = false;  // --twice: run again with the same seed, which must give the same events
	// --other-seed: run again with this seed, which must give the same tokens (0: do not).
	uint64_t other_seed = 0;

	// ---- the modes that run many
	bool suite = false;
	std::string only;                   // --suite: the scenarios whose names begin with this (empty: all)
	int random = 0;                     // --random N: N runs with random faults
	int first_seed = 0;                 // the first of their seeds
	bool prints_long_pauses = false;    // print those with a long pause
	bool has_harsh_conditions = false;  // more loss and jitter, and two slow nodes
	bool is_longer_run = false;         // more tokens and more faults
	bool has_long_prompt = false;       // a prompt of 256 tokens
	// The same prompt in chunks of 64 tokens, whose values have many pieces. Half the seeds lose datagrams (with
	// has_harsh_conditions, all of them).
	bool has_long_chunks = false;

	// ---- what is printed of the run
	bool verbose = false;
	// --moments: with --verbose, the moments that a fault can be aimed at (cluster/moments.h), and whom each fault
	// strikes.
	bool moments = false;
	bool account = false;  // --account: where the time of each step goes (account.h)
	// --account-node N FROM TO: with --account, node N's datagrams between second FROM and second TO. Asks get a
	// line for each datagram. The pieces of a value to or from one peer share a line.
	int account_node = protocol::no_node;
	double account_from = 0;
	double account_to = 0;
	// --roster-convergence: how long the nodes take to know where each other is (roster_convergence.h).
	bool roster_convergence = false;
	// --liveness-ages: how long ago the nodes knew each other alive, second by second (liveness_ages.h).
	bool liveness_ages = false;
	// --events FILE: the run's events are written there as they happen (base/record.h). For a single run only.
	std::string events;
	// --pace FILE: the parts of each recovery are appended there, a line each (append_pace_lines, report.h).
	std::string pace;
	// --protocol-cost PCT: the protocol's own work is counted and printed. If it takes more than PCT% of a device's
	// core on average, that is a problem (0: only printed; below 0: not counted).
	double protocol_cost = -1;

	// ---- what was given
	std::set<std::string> given;    // the names of the options given: a mode does not overrule them
	std::vector<std::string> args;  // the arguments in order, for the run event's command
};

// The layout of the scenarios and of most tests: 3 stages of 3 shards, two nodes on each shard and four more (22
// nodes), and three shards in each storage.
void use_small_layout(SimulateOptions &options, int n_gen = 40);
SimulateOptions small_layout(int n_gen = 40);

// False: they are not valid options. The reason is printed on stderr.
bool parse(SimulateOptions &options, const std::vector<std::string> &args);
// The options as one line of text, for reports.
std::string describe(const SimulateOptions &options);

}  // namespace simulator
