// --protocol-cost: the protocol's own work, counted with the host's performance counters.
#pragma once
#include <string>
#include <vector>

#include "simulator/cluster/simulated_cluster.h"

namespace simulator {

// The `counts inputs` line: for each kind of input the most instructions that one took, and the time of the largest on
// the device's core.
common::Line max_input_work_line(const SimulatedDevice &device);

void print_protocol_cost(const SimulatedCluster &cluster);
// The problems: the work takes more than max_core_percent of a device's core on average (0 or less: nothing is
// checked); or, in a run without faults, the inputs of some kind take over a quarter more instructions in the last
// eighth of the tokens than in the first. No formula gives the quarter.
std::vector<std::string> check_protocol_cost(const SimulatedCluster &cluster, double max_core_percent, bool has_faults);

}  // namespace simulator
