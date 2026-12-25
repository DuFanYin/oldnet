// Runs with faults drawn at random from a seed (--random).
#pragma once
#include "simulator/run/options.h"

namespace simulator {

SimulateOptions drawn(const SimulateOptions &base, int seed);	// a seed's run
int random_runs(const SimulateOptions &base);			// 0: every run passed

}	// namespace simulator
