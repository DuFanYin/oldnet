// A simulated node, put together as runtime/node/node.cpp puts together a real one: its device, its storage, its
// compute side and its way out to the network. It also carries out what happens to the process.
#pragma once
#include <vector>

#include "protocol/io/network.h"
#include "simulator/network/network.h"
#include "simulator/node/compute.h"

namespace simulator {

// Sends what a node's process sends, once the node's core has done the work of sending it.
struct SimulatedNodeNetwork : protocol::NodeNetwork {
	SimulatedNodeNetwork(SimulationEnvironment &env, Network &network, SimulatedDevice &device)
		: env_(env),
		  network_(network),
		  device_(device)
	{
	}
	void send(int to, std::vector<char> &&datagram) override;

private:
	SimulationEnvironment &env_;
	Network &network_;
	SimulatedDevice &device_;
};

struct SimulatedNode {
	SimulatedNode(SimulationEnvironment &env, Network &network, int id);
	SimulatedDevice device;
	FakeStorage storage;
	FakeCompute compute;
	// What the device and the compute side had counted when this process started. The counts lines say what came
	// since, as a real node's do.
	struct CountedBefore {
		uint64_t core_charged_ns = 0, core_wait_count = 0, core_wait_ns = 0, storage_wait_ns = 0;
		FakeCompute::Counts compute;
	};
	CountedBefore counted_before;

	void start();  // a new process, with an empty memory
	void power_off();
	void stop();    // its process does not run; its kernel still queues what arrives
	void freeze();  // its kernel does not run either: what arrives is lost
	void resume();  // it takes what its kernel queued
	void wipe();    // only while off: its storage, incarnation included
	void receive(int from, std::vector<char> &&datagram);
	// The storage report that its own steps go by: the tables count as they were when its weights were loaded
	// (HostedShard::storage_diff_for_steps).
	protocol::StorageDiff storage_diff_at_load() const;

private:
	SimulationEnvironment &env_;
	void drop_process_state();  // what the process held, and what it asked of the device
};

}  // namespace simulator
