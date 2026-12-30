// How long a step is due to take on the nodes that compute now, while storages take in copies or not. It does not
// depend on how many nodes each shard has: a node gives its values first to the nodes paired with it, and a step goes
// at the pace of those. Steps one after another are in step_schedule.h, a catch-up in expected_catch_up.h.
#pragma once
#include <cstdint>

#include "simulator/oracle/recovery_facts.h"

namespace simulator {

// A step that takes step_s, or longer because storages take in copies. If every storage with a stage's tables does, a
// step that reads its table rows as it begins, those of the token before it, waits for what is left of a turn of a
// copy, and no more than one step goes by for each turn.
enum class RowsRead : uint8_t { ahead, as_it_begins };
double beside_copies_s(const RecoveryFacts &facts, double step_s, double log_s, RowsRead rows);
// On the slowest stage: the step, or the write of its log if that is longer.
double step_made_again_s(const RecoveryFacts &facts, const RecoveryRates::Step &rates);
// Until a node that does not answer is asked no more, and another in its place.
double given_up_s(const RecoveryRates &rates);
// From the requester's first word until the nodes have the request.
double request_arrival_s(const RecoveryFacts &facts, int requester);

}  // namespace simulator
