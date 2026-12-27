// The planning's data of a model (planning/model_data.h), made of its GGUF: what one of P nodes holds of each layer and
// of the head, split as chosen (model/costs/splits.h), a token's bytes of each kind of value, the all-reduces a layer's
// step waits at, a request's KV cache by layer, and a step's graphs as measured (model/costs/graph_sizes.h). The
// planning (planning/budget.h) divides the layers and reckons a node's memory by it; the runtime
// (runtime/node/budget.h) and model-info take it from here. And how long a decode step takes on a layout.
#pragma once
#include <cstdint>
#include <vector>

#include "model/gguf_model.h"
#include "model/hparams.h"
#include "model/shard.h"
#include "planning/model_data.h"
#include "planning/speeds.h"

namespace model {

// of the model g's tensors, for P nodes a stage of S shards in all (G P), split as sp says, a KV cache of n_ctx
// positions and steps of `tokens` tokens at most; dies unless the model splits so
planning::ModelData model_costs(const GgufModel &g, int P, int S, int n_ctx, int tokens, const Splits &sp);

// A stage as a decode step's time depends on it: its layers, and the bytes that a node of it reads in the step.
struct StageReads {
	int first = 0, last = 0;
	uint64_t bytes = 0;
};

// The time of a decode step on a layout, ms, by the network's cost rule (model/costs/splits.h):
// - each stage reads its weights, its rows of the head among them, and waits at its all-reduces;
// - each stage but the last puts its output on its uplink, then the output travels one way; where the handoff is an
//   all-reduce of the two stages, its partial sums follow on the same uplink, and it is waited at instead;
// - the head takes three one-way delays: its input goes to every shard, each shard's best token to the stage that takes
//   the next step, and the token to the first stage.
double decode_step_ms(const Hparams &hparams, const Splits &splits, int P, const std::vector<StageReads> &stages,
	const planning::Speeds &speeds);

}  // namespace model
