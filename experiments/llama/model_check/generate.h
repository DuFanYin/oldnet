// The tokens that the nodes of a run must give (runtime/).
#pragma once
#include "experiments/llama/model_check/options.h"

namespace experiments {

// Every layer split over o.split nodes of this process, each request's prompt cut into steps as the protocol cuts it
// (RequestSteps), then o.n_gen tokens generated greedily. Written to o.gen (".<i>" after it for the i-th of several
// requests).
bool gen_split(const CheckOptions &o);

}  // namespace experiments
