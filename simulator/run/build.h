// Builds a run from its facts, and works out how long it may take.
#pragma once
#include <cstdint>
#include <memory>

#include "common/time.h"
#include "planning/budget.h"
#include "simulator/cluster/simulated_cluster.h"
#include "simulator/run/run_facts.h"

namespace simulator {

// Only with SimulateOptions::model_data. Throws std::invalid_argument if the data is of another layout.
planning::Budget plan_of(const RunFacts &facts);
// Throws std::invalid_argument if a fault is not valid; and, with model data, if the data is of another layout or the
// plan does not fit the nodes.
[[nodiscard]] std::unique_ptr<SimulatedCluster> build(const RunFacts &facts, uint64_t seed);

// The longest a run may take.
protocol::Time latest_end_at(const RunFacts &facts, const SimulatedCluster &cluster);

}  // namespace simulator
