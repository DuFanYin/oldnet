// The hand-written scenarios, each with its prediction, and runs broken on purpose to test the checks (--suite).
#pragma once
#include "simulator/run/options.h"

namespace simulator {

[[nodiscard]] int run_suite(const SimulateOptions &base);  // 0: every one as predicted

}  // namespace simulator
