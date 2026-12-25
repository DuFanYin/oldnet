// --protocol-cost: the protocol's own work, counted on the host's counters, said (and a problem past its limit).
#pragma once
#include "simulator/cluster/simulated_cluster.h"
#include "simulator/run/report.h"

namespace simulator {

void protocol_cost(const SimulatedCluster &sim, double limit, bool steady, RunResult &r, bool print);

}	// namespace simulator
