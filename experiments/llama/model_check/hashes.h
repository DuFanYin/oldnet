// The model as hashes, so that two builds of it can be compared bit for bit: of the weights that each node holds once
// loaded, and of what the nodes compute at each step. And two stages against one: the handoff between them leaves every
// bit as it is.
#pragma once
#include "experiments/llama/model_check/options.h"

namespace experiments {

// Every shard of options.split nodes a stage (one node if 0), loaded one after another as a node loads it. A line for
// what the load took, for each tensor as it is in memory (type, shape, buffer, bytes, and a hash of them), and for each
// table that the shard reads rows of.
void hash_weights(const CheckOptions &options);

// options.prompts[0] in steps of at most options.chunk_len tokens, then options.n_gen tokens generated greedily, on
// options.split nodes a stage, the stages divided as options.division says. Twice: with every named tensor hashed, when
// no graph is kept, and with the graphs kept. A line for each hash. False if the ranks of a stage differ in what they
// must share, or the second pass in what both give: each layer's experts, the output, the logits and the tokens.
bool hash_steps(const CheckOptions &options);

// The same steps on one stage, then on two (options.division, or the layers halved). True if every layer's output and
// experts, the last stage's output, the logits and the tokens are the same bits on both.
bool check_handoff(const CheckOptions &options);

}  // namespace experiments
