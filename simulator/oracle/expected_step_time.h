// How long a step is due to take on the nodes that compute now, while storages take in copies or not. The requests that
// should make progress take turns on the nodes, so each step takes as many times as long as there are such requests.
#pragma once
#include <cstdint>

#include "simulator/oracle/recovery_facts.h"

namespace simulator {

// Through every stage and the head.
double all_stages_step_s(const RecoveryFacts &facts, uint32_t request, int32_t step);
// On the slowest stage: the step, or the write of its log if that is longer.
double catch_up_step_s(const RecoveryFacts &facts, uint32_t request, int32_t step);
// The writes of the logs that the step after a catch-up up to last_step waits for.
double unwritten_logs_s(const RecoveryFacts &facts, uint32_t request, int32_t last_step);

}  // namespace simulator
