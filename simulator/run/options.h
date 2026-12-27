// simulate's options: a run's layout, network, device, made-up model, faults and checks, and the modes that run
// many (--suite, --random).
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
	int G = Target::G, P = Target::P, replication = Target::replication, spares = Target::spares, store = Target::store;
	int requests = 1, n_gen = 16, prompt = 20;
	double start = 1;		// the first request starts then
	double stagger = 2;		// ... each next this long after the one before it is done
	double every = -1;		// ... or, 0 or more, this long after the one before it started, done or not
	bool one_requester = false;	// all of them asked by one requester, which gives up the one before if it is not done
	int requesters() const { return one_requester ? std::min(requests, 1) : requests; }
	double seconds = 0;		// the longest a run may take (0: from the run's facts, run.cpp)
	protocol::Settings set;
	NetConfig net;
	device::DeviceSpec device = device::duo256m();	// the nodes' (its memory 0: not watched), but those of another kind
	// --kind NAME:NODES:OPTION=X,..: these nodes are of a kind of device of that name, which is as the others' but for
	// what the options of the device say of it (storage-mbs, storage-ms, storage-gb, mem-mb, mem-gbs)
	using DeviceOption = void (*)(device::DeviceSpec &, double);
	struct Kind {
		std::string given, name;
		std::vector<int> nodes;
		std::vector<std::pair<DeviceOption, double>> other;
	};
	std::vector<Kind> kinds;
	std::vector<int> slow;		// --slow N: node N is of a kind that takes three times as long to compute
	SimulationConfig config;
	// --model-data FILE: the planning's data of the model on the run's layout (planning/model_data.h, model-info
	// --model-data). With it a run whose plan does not fit its nodes is refused, as a real node refuses it
	// (run.cpp, planned); without, the settings'
	std::shared_ptr<const planning::ModelData> data;
	uint64_t seed = 1, other = 0;
	std::vector<std::string> faults;
	bool verbose = false, twice = false, suite = false, each = false;
	bool moments = false;		// --moments: with --verbose, the moments a fault can be aimed at, as they come (cluster/moments.h)
	bool account = false;		// --account: where a step's time goes, on its lines (run.cpp)
	int account_node = -1;		// --account-node N FROM TO: with --account, node N's datagrams from FROM to TO s, a line
	double account_from = 0, account_to = 0;	// each: an ask as it is; a value's pieces to or from one peer as one line
	bool whereabouts = false;	// --whereabouts: how long the nodes took to know where each other is, said at the end (run.cpp)
	bool ages = false;		// --ages: how long ago the nodes knew each other alive, second by second, said at the end (run.cpp)
	std::string events;		// --events FILE: the run's events written there, as they happen (base/record.h); of one run only
	std::string pace;		// --pace FILE: each part of each recovery and how long it took (Pace::took), added to it, a line each
	std::string only;		// --suite: the scenarios whose names begin so (none: all)
	double protocol_cost = -1;	// --protocol-cost PCT: the protocol's own work counted, said, and a problem past PCT% of
					// a device's core on average (0: said only; below 0: not counted)
	int random = 0, first = 0;
	bool hard = false, longer = false, prefill = false;
	bool chunks = false;		// a prompt in chunks of 64 (values of many pieces), half the seeds with datagrams lost
	std::set<std::string> given;	// the options given (a mode does not change them behind one's back)
	std::vector<std::string> args;	// ... as they were given, in order (the run event's command)
};

bool parse(SimulateOptions &o, const std::vector<std::string> &args);	// false: not options (said on stderr)
std::string describe(const SimulateOptions &o);				// the switches a run had

}	// namespace simulator
