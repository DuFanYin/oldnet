// What all parts of a run share.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "device/clock.h"
#include "device/devices.h"
#include "protocol/base/bytes.h"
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
	double dropped_step_answer_probability = 0;  // that a dropped step still answers, with wrong data
};

struct SimulationConfig {
	FakeModel model;
	PlantedBugs bugs;
};

struct SimulatedStepTimes;

// One copy of each logged value, shared by all nodes: the nodes of a stage log the same values, and those of a long
// prompt are large. A value is freed once no storage holds it.
class LogValuePool {
public:
	using Bytes = protocol::SharedBytes;
	// The given bytes, or the copy already kept if it has the same name and the same bytes.
	Bytes share(const protocol::LogId &id, const protocol::ValueName &name, Bytes bytes)
	{
		std::weak_ptr<const std::vector<char>> &shared = values_[id][name];
		Bytes kept = shared.lock();
		if (kept && *kept == *bytes)
			return kept;
		shared = bytes;
		return bytes;
	}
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
	EventQueue queue;
	protocol::Layout layout;
	protocol::Settings settings;
	const device::Devices devices;  // by node
	SimulationConfig config;
	uint64_t seed;
	std::map<uint32_t, Reference> references;  // by request number, from 1 in the order they were added
	std::map<protocol::RequestId, uint32_t> numbers_in_run;
	uint32_t number_in_run(const protocol::RequestId &request) const  // 0: no request has that name
	{
		const auto found = numbers_in_run.find(request);
		return found != numbers_in_run.end() ? found->second : 0;
	}
	const device::ThreadCounters *counters = nullptr;  // for the protocol's own work (null: not measured)
	SimulatedStepTimes *step_times = nullptr;          // receives the times of each step (null: not kept)

	RunRecord record{ queue };
	LogValuePool log_value_pool;

	const ModelOnLayout model;
	const protocol::Graph graph;  // every node on its home shard

	SimulationEnvironment(const protocol::Layout &run_layout, const protocol::Settings &settings,
		const device::Devices &run_devices, const SimulationConfig &run_config, uint64_t run_seed);
};

}  // namespace simulator
