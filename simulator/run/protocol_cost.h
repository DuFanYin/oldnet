// --protocol-cost: the protocol's own work, counted with the host's performance counters.
#pragma once
#include <string>
#include <vector>

#include "simulator/cluster/simulated_cluster.h"

namespace simulator {

// A node's `counts inputs` line: for each kind of input (WorkMeter::Input) the most instructions one input took, and
// the time of the largest on the device's core.
device::Line inputs_line(const SimulatedDevice &device);

// Prints the protocol's work (WorkMeter::WorkTotals) if `prints` is set. If `limit` is above 0, it returns these
// problems: the work takes more than `limit` percent of a device's core on average; or, in a run without faults, the
// inputs of some kind take over a quarter more instructions in the last eighth of the tokens than in the first.
std::vector<std::string> protocol_cost(const SimulatedCluster &cluster, double limit, bool has_faults, bool prints);

}  // namespace simulator
