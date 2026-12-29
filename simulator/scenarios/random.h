// Runs with random faults drawn from a seed (--random).
#pragma once
#include "simulator/run/options.h"

namespace simulator {

SimulateOptions random_options(const SimulateOptions &base, int seed);  // the run of this seed
[[nodiscard]] int run_random_seeds(const SimulateOptions &base);        // 0: every run passed

}  // namespace simulator
