// A simulated node, put together as runtime/node/node.cpp puts together a real one: its device, its storage, its
// compute side and its way out to the network. It also carries out what happens to the process: start, power off, stop,
// resume, and the wipe of its storage. A new process keeps nothing that an earlier one held in memory.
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

	void start();                      // its process starts with an empty memory and loads its home shard
	void power_off();                  // its power goes, and its process with it
	void stop();                       // its process does not run; its kernel still queues what arrives
	void freeze();                     // its kernel does not run either: what arrives is lost
	void resume(EndpointHost &hosts);  // it runs again and takes, through hosts, what its kernel queued
	void wipe();                       // only while off: empties its storage, incarnation included
	// Gives its process a datagram, in turn on the core. While it is stopped its kernel holds the datagram, or
	// loses it if frozen.
	void receive(int from, std::vector<char> &&datagram);
	// The storage report that its own steps go by: the tables count as they were when its weights were loaded
	// (HostedShard::storage_diff_for_steps).
	protocol::StorageDiff storage_diff_at_load() const;

private:
	SimulationEnvironment &env_;
	void drop_process_state();  // drops what the process held and what it asked of the device
};

}  // namespace simulator
