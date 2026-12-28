// The model against llama.cpp's outputs for a prompt (reference.h).
#pragma once
#include "experiments/llama/model_check/options.h"

namespace experiments {

// The reference prompt end to end: every saved tensor of the prefill and the first decode
// steps, and the greedy tokens. Returns true if all match bit for bit.
bool check_ref(const CheckOptions &o);

// Every layer alone on llama.cpp's input for it. Returns true if all match bit for bit.
bool check_layerwise(const CheckOptions &o);

// The reference prompt with every layer split over o.split nodes in one process (local_nodes.h), fed llama.cpp's
// tokens. Reports the tokens and logits against llama.cpp's. Passes if the nodes' hidden states are identical at every
// step and, with split 1, everything matches bit for bit. Above that the correctness is check_split_layerwise's.
bool check_split(const CheckOptions &o);

// Every layer alone on llama.cpp's input for it, split over o.split nodes (bit for bit with split 1).
// True if the nodes agree, the median of each kind of layer is within 1e-6 and every layer within 1e-2. Says the tokens
// that went to other experts than llama.cpp's (by the reference's ffn_moe_probs, which dump-ref saves by default).
bool check_split_layerwise(const CheckOptions &o);

}  // namespace experiments
