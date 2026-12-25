// A run built, run to its end and judged.
#pragma once
#include <cstdint>
#include <memory>

#include "simulator/cluster/simulated_cluster.h"
#include "simulator/run/options.h"
#include "simulator/run/report.h"

namespace simulator {

RunResult run(const SimulateOptions &o, uint64_t seed, bool print);

}	// namespace simulator
