// How long a step is due to take on the nodes that compute now, while storages take in copies or not. It does not
// depend on how many nodes each shard has: a node gives its values first to the nodes paired with it, and a step goes
// at the pace of those. A catch-up is in expected_catch_up.h.
#pragma once
#include <cstdint>

#include "simulator/oracle/recovery_facts.h"

namespace simulator {

// Of the step: a prompt's chunk, or a token.
const RecoveryRates::Step &step_rates(const RecoveryFacts &facts, uint32_t request, int32_t step);
// The requests that should make progress take turns on the nodes, so each step takes as many times as long as there are
// such requests.
double with_requests_taking_turns_s(const RecoveryFacts &facts, double step_s);
// Through every stage and the head.
double all_stages_step_s(const RecoveryFacts &facts, uint32_t request, int32_t step);
// On the slowest stage: the step, or the write of its log if that is longer.
double step_made_again_s(const RecoveryFacts &facts, const RecoveryRates::Step &rates);
// After the step before it, on the last stage. A step of one token takes the token of the step before, so it is due
// once through every stage. The chunks of a prompt go through the stages one behind the other, at the slowest one's
// pace.
double following_step_s(const RecoveryFacts &facts, uint32_t request, int32_t step);
// Until a node that does not answer is asked no more, and another in its place.
double given_up_s(const RecoveryRates &rates);
// From the requester's first word until the nodes have the request.
double request_arrival_s(const RecoveryFacts &facts, int requester);
// The writes of the logs that the step after a catch-up up to last_step waits for.
double unwritten_logs_s(const RecoveryFacts &facts, uint32_t request, int32_t last_step);

}  // namespace simulator
