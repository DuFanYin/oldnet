// What all parts of a run share: the time (the event queue), the layout, settings and configuration, the references,
// the made-up model on the layout, the run's record, and what measures the work and the steps.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "device/clock.h"
#include "device/devices.h"
#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "protocol/io/compute.h"
#include "protocol/io/network.h"
#include "protocol/io/storage.h"
#include "protocol/transport/datagram.h"
#include "simulator/base/event_queue.h"
#include "simulator/base/record.h"
#include "simulator/model/model_on_layout.h"
#include "simulator/model/reference.h"

namespace simulator {

// Misbehaviour of the compute side that the protocol must tolerate.
struct PlantedBugs {
	double dropped_step_answer_probability = 0;  // chance that a dropped step still answers, with wrong data
};

struct SimulationConfig {
	FakeModel model;
	PlantedBugs bugs;
};

struct SimulatedStepTimes;

// One copy of each logged value, shared by all nodes. The nodes of a stage log the same values of a request, and those
// of a long prompt are large. share() returns the given bytes, or the copy already kept if it has the same name and the
// same bytes. A value is freed once no storage holds it.
class LogValuePool {
public:
	using Bytes = std::shared_ptr<const std::vector<char>>;
	Bytes share(const protocol::LogId &id, const protocol::ValueName &name, Bytes bytes)
	{
		std::weak_ptr<const std::vector<char>> &shared = values_[id][name];
		if (Bytes same = shared.lock(); same && *same == *bytes)
			return same;
		shared = bytes;
		return bytes;
	}
	// Called when a storage no longer holds that log.
	void drop_unused(const protocol::LogId &id)
	{
		const auto log = values_.find(id);
		if (log == values_.end())
			return;
		std::erase_if(log->second, [](const auto &value) { return value.second.expired(); });
		if (log->second.empty())
			values_.erase(log);
	}

private:
	std::map<protocol::LogId, std::map<protocol::ValueName, std::weak_ptr<const std::vector<char>>>> values_;
};

struct SimulationEnvironment {
	EventQueue queue;  // the time and the events due
	protocol::Layout layout;
	protocol::Settings settings;
	const device::Devices devices;  // by node: memory (0: not checked), speed of its reads, storage and core
	SimulationConfig config;
	uint64_t seed;
	std::map<uint32_t, Reference> references;  // by request number, from 1 in the order they were added
	std::map<protocol::RequestId, uint32_t> numbers_in_run;           // the number in this run of each request
	uint32_t number_in_run(const protocol::RequestId &request) const  // 0: no request has that name
	{
		const auto found = numbers_in_run.find(request);
		return found != numbers_in_run.end() ? found->second : 0;
	}
	const device::ThreadCounters *counters = nullptr;  // measure the protocol's own work (null: not measured)
	SimulatedStepTimes *step_times = nullptr;          // receives the times of each step (null: not kept)

	RunRecord record{ queue };  // the hash, the events, the failed checks
	LogValuePool log_value_pool;

	// The made-up model on the layout, and the protocol's graph of a request's values with every node on its home
	// shard.
	const ModelOnLayout model;
	const protocol::Graph graph;

	SimulationEnvironment(const protocol::Layout &run_layout, const protocol::Settings &settings,
		const device::Devices &run_devices, const SimulationConfig &run_config, uint64_t run_seed);
};

}  // namespace simulator
