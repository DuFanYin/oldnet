// --protocol-cost: the protocol's own work, counted on the host's counters, said (and a problem past its limit).
#pragma once
#include "simulator/cluster/simulated_cluster.h"
#include "simulator/run/report.h"

namespace simulator {

// The most one input to a node's protocol took on it, as its counts line: the instructions, by the input's kind (WorkMeter::
// Input), and the time on its core, ns
device::Line inputs_most(const Machine &m);

void protocol_cost(const SimulatedCluster &sim, double limit, bool steady, RunResult &r, bool print);

}	// namespace simulator
