// A run built, run to its end and judged.
#pragma once
#include <cstdint>
#include <memory>

#include "simulator/cluster/simulated_cluster.h"
#include "simulator/options.h"
#include "simulator/report.h"

namespace simulator {

// the cluster of a run of o with seed, its faults scheduled (last_fault: when the last is due; bad: one did not parse)
std::unique_ptr<SimulatedCluster> build(const SimulateOptions &o, uint64_t seed, double *last_fault = nullptr, bool *bad = nullptr);
RunResult run(const SimulateOptions &o, uint64_t seed, bool print);

}	// namespace simulator
