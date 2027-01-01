// How fast a run's recoveries and its steps are to go, from the run's facts.
#pragma once
#include "planning/recovery_bound.h"
#include "simulator/oracle/recovery_rates.h"
#include "simulator/run/run_facts.h"

namespace simulator {

// What the oracle judges recoveries by.
RecoveryRates rates_of(const RunFacts &facts);
planning::RecoveryBound recovery_bound_of(const RunFacts &facts, const RecoveryRates &rates);
// How long after its start a request's last token is due at the latest, if nothing is lost: the time of its steps on
// the nodes that the run starts with, times unharmed_request_margin. The steps' time is an average, so one request
// may take longer than it; the margin is what a run waits for it before the request counts as not done.
inline constexpr double unharmed_request_margin = 1.4;
double longest_unharmed_request_s(const RunFacts &facts);

}  // namespace simulator
