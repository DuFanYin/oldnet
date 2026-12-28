// Builds a run, runs it to its end and judges it.
#pragma once
#include <cstdint>

#include "simulator/run/options.h"
#include "simulator/run/report.h"

namespace simulator {

// Both throw std::invalid_argument, and nothing runs, if build refuses the run or if a setting that was not given by
// hand does not suit the run's conditions (planning/numbers.h).
RunResult run(const SimulateOptions &options, uint64_t seed);  // prints nothing
RunResult run_and_print(const SimulateOptions &options, uint64_t seed);

}  // namespace simulator
