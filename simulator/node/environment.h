// What every part of a run reads: time (the event queue), the layout, the settings, the configuration, the references;
// the run's record (its hash, the lines logged WRONG); the model on the layout; what the parts count for the report.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "device/spec.h"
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
	device::DeviceSpec device = device::duo256m();	// its memory (0: not watched), storage, core
	FakeModel model;
	PlantedBugs bugs;
	uint64_t work_ns(uint64_t instructions) const { return device.core.of(instructions); }	// on the device's core
	// The device's core, a message a node takes in that says something charged the protocol's work as the model counts
	// it (ProtocolWork): what the run's plan and its conditions reckon with, as its nodes are charged
	device::CoreCosts core() const
	{
		device::CoreCosts c = device.core;
		c.message_instructions = model.work.message;
		return c;
	}
};

struct StepAccount;

struct SimulationEnvironment {
	EventQueue queue;		// time: the events due
	protocol::Layout layout;
	protocol::Settings set;
	SimulationConfig config;
	uint64_t seed;
	std::vector<double> slow;	// by node: its compute this many times slower (empty: none)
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

	// the model on the layout; the protocol's graph of a request's values on it, the layout's (every node on its home)
	const ModelOnLayout model;
	const protocol::Graph graph;

	SimulationEnvironment(const protocol::Layout &l, const protocol::Settings &s, const SimulationConfig &c, uint64_t seed);
};

}	// namespace simulator
