// The small device that a node of a run stands for: everything of it that the plan gives the node, made and joined.
#pragma once
#include <cstddef>
#include <memory>

#include "device/spec.h"
#include "model/model.h"
#include "model/run/compute_device.h"
#include "protocol/io/network.h"
#include "runtime/emulated/core.h"
#include "runtime/emulated/host_costs.h"
#include "runtime/emulated/network.h"
#include "runtime/emulated/shared_core.h"
#include "runtime/input_gate.h"
#include "runtime/loop.h"
#include "runtime/node/storage_thread.h"
#include "runtime/run_plan.h"

namespace runtime {

class EmulatedDevice {
public:
	// The device that the plan gives node id. Null if that is the host itself: the plan says neither a CPU nor a
	// core nor a storage of its own. Throws if it says a CPU, and not the host's costs that it is charged by.
	static std::unique_ptr<EmulatedDevice> for_node(
		const RunPlan &plan, int id, Loop &loop, StorageThread &storage_thread);

	// Each lives as long as this does.
	InputGate &gate() { return core_ ? static_cast<InputGate &>(*core_) : at_once_; }
	// The network that the node's protocol sends on, in front of the real one. Asked once.
	protocol::NodeNetwork &network(protocol::NodeNetwork &real);

	// What a shard that the node loaded is computed on. It may be asked on any thread. Made anew at each call;
	// throws if the costs measured do not cover the model (EmulatedComputeDevice::check_costs).
	std::unique_ptr<model::ComputeDevice> make_compute_device(const model::Model &model);

	// Of datagrams that leave later.
	size_t waiting_bytes() const { return network_ ? network_->waiting_bytes() : 0; }
	void log_counts() const;  // the core's counts line

private:
	EmulatedDevice(const RunPlan &plan, int id, Loop &loop, StorageThread &storage_thread);

	const device::DeviceSpec spec_;
	const int chunk_len_;  // the most tokens of a step
	Loop &loop_;
	StorageThread &storage_thread_;
	HostCosts costs_;                     // if the CPU is emulated
	InputGate at_once_;                   // if the core is not charged
	std::unique_ptr<EmulatedCore> core_;  // if it is
	SharedCore uncharged_core_;           // what the compute waits behind if it is not
	std::unique_ptr<EmulatedNetwork> network_;
};

}  // namespace runtime
