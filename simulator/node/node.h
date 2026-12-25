// A node of the simulation, put together as runtime/node/node.cpp puts a real one: its device (machine.h), its storage
// (storage.h), its compute side (compute.h) and its way out (the network's); and the lives of its process: it starts,
// goes with the power, is stopped and goes on, and its storage is wiped. The process holds nothing of a life before
// it: what it held goes with the power and again as it starts.
#pragma once
#include <string>
#include <vector>

#include "protocol/io/network.h"
#include "simulator/network/network.h"
#include "simulator/node/compute.h"

namespace simulator {

// what a node's process sends goes to the network once its core has sent it; what it logs, to the run's record
struct NodeIo : protocol::NodeNetwork {
	NodeIo(SimulationEnvironment &env, Network &net, Machine &m) : env(env), net(net), m(m) {}
	void send(int to, std::vector<char> &&d) override;
	void log(const std::string &line) override;

private:
	SimulationEnvironment &env;
	Network &net;
	Machine &m;
};

struct SimulatedNode {
	SimulatedNode(SimulationEnvironment &env, Network &net, int id);
	Machine machine;
	FakeStorage store;
	FakeCompute compute;

	void start();				// its process starts: its memory empty, its storage as it is; it loads its home shard
	void power_off();			// its power goes, its process with it
	void stop(bool kernel_too);		// its process does not run (kernel_too: nor its kernel, which loses what comes)
	void resume(EndpointProcesses &hosts);	// ... runs again: what its kernel took is taken again, through hosts
	void wipe();				// (off) its storage emptied, its incarnation with it
	void take(int from, std::vector<char> &&d);	// a datagram for its process, in its turn of the core (or held, stopped)
	// what it says of its storage where that is not as the layout has it, as its own steps go by it: the tables as they
	// were when its weights were loaded (Residence::as_loaded)
	protocol::OffLayout as_loaded() const;

private:
	SimulationEnvironment &env;
	void process_gone();		// what the process held, and what it asked of the device
};

}	// namespace simulator
