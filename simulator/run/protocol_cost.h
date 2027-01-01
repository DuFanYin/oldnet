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
// The problems: an input of some kind, or a piece sent, is charged more than max_percent_apart percent above or below
// the instructions that the run counted for one on average (below 0: nothing is checked). A kind of which fewer than a
// hundred came is not judged. For the run that a layout's InputInstructions are counted on (tests/simulations.py):
// another run's inputs do other work.
std::vector<std::string> check_charged_work(const SimulatedCluster &cluster, double max_percent_apart);

}  // namespace simulator
