// The planning's data of a model (planning/model_data.h), made of its GGUF: what one of P nodes holds of each layer and
// of the head, split as chosen (planning/step_time.h), a token's bytes of each kind of value, the all-reduces a layer's
// step waits at, a request's KV cache by layer, and a step's graphs as measured (model/costs/graph_sizes.h). The
// planning (planning/budget.h) divides the layers and reckons a node's memory by it; the runtime
// (runtime/node/budget.h) and model-info take it from here.
#pragma once
#include "model/gguf_model.h"
#include "model/shard.h"
#include "planning/model_data.h"

namespace model {

// of the model g's tensors, for P nodes a stage of S shards in all (G P), split as sp says, a KV cache of n_ctx
// positions and steps of `tokens` tokens at most; throws unless the model splits so
planning::ModelData model_costs(const GgufModel &g, int P, int S, int n_ctx, int tokens, const Splits &sp);

}  // namespace model
