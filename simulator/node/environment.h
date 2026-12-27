// What every part of a run reads: time (the event queue), the layout, the settings, the configuration, the references;
// the run's record (its hash, the lines logged WRONG); the model on the layout; what the parts count for the report.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "device/devices.h"
#include "protocol/base/layout.h"
#include "device/clock.h"
#include "protocol/io/compute.h"
#include "protocol/io/network.h"
#include "protocol/io/storage.h"
#include "protocol/base/settings.h"
#include "protocol/base/graph.h"
#include "protocol/transport/datagram.h"
#include "simulator/base/event_queue.h"
#include "simulator/model/model_on_layout.h"
#include "simulator/model/reference.h"
#include "simulator/base/record.h"

namespace simulator {

// a compute side that misbehaves, as the protocol must bear
struct PlantedBugs {
	double forgotten_answer = 0;		// a step forgotten still calls back, at random, with changed data
};

struct SimulationConfig {
	FakeModel model;
	PlantedBugs bugs;
};

struct StepAccount;

// The bytes of the nodes' logs' values, kept once for all the nodes: those of a stage log the same values of a request,
// each a copy of its own of a long prompt's otherwise. A node's storage is given its value back, or one that another's
// holds of the same name with the same bytes; what no storage holds is kept no more
class LoggedValues {
public:
	using Bytes = std::shared_ptr<const std::vector<char>>;
	Bytes one(const protocol::LogId &id, const protocol::Name &n, Bytes bytes)
	{
		std::weak_ptr<const std::vector<char>> &held = values[id][n];
		if (Bytes same = held.lock(); same && *same == *bytes)
			return same;
		held = bytes;
		return bytes;
	}
	void dropped(const protocol::LogId &id)	// a storage holds that log no more
	{
		const auto l = values.find(id);
		if (l == values.end())
			return;
		std::erase_if(l->second, [](const auto &v) { return v.second.expired(); });
		if (l->second.empty())
			values.erase(l);
	}

private:
	std::map<protocol::LogId, std::map<protocol::Name, std::weak_ptr<const std::vector<char>>>> values;
};

struct SimulationEnvironment {
	EventQueue queue;		// time: the events due
	protocol::Layout layout;
	protocol::Settings set;
	const device::Devices devices;	// by node: its memory (0: not watched) and how fast it reads, storage, core
	SimulationConfig config;
	uint64_t seed;
	std::map<uint32_t, Reference> refs;	// by request, numbered from 1 as they were given to their requesters
	std::map<protocol::RequestId, uint32_t> requests;	// ... a request's number here, by its name
	uint32_t request_no(const protocol::RequestId &r) const	// (0: none asked by that name)
	{
		const auto i = requests.find(r);
		return i != requests.end() ? i->second : 0;
	}
	const device::ThreadCounters *counters = nullptr;	// the protocol's own work is counted with them (none: not counted)
	StepAccount *step_account = nullptr;			// each step's times are kept in it (none: not kept)

	Record record{ queue };	// the record: the hash, the lines logged
	LoggedValues logged;

	// the model on the layout; the protocol's graph of a request's values on it, the layout's (every node on its home)
	const ModelOnLayout model;
	const protocol::Graph graph;

	SimulationEnvironment(const protocol::Layout &l, const protocol::Settings &s, const device::Devices &d, const SimulationConfig &c, uint64_t seed);
};

}	// namespace simulator
