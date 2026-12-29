// The bytes that a node's graphs take, for the planning (planning/model_data.h, GraphTable): each graph that a step
// builds, built by a Runner on the model's metadata alone (model/run/runner.h, Sizing) and sized by ggml's allocator. A
// stage's graphs are its layers' sum, so each layer is measured once, its opening graph (Subgraph::opens) both as a
// stage's first layer and as another.
#pragma once
#include <cstdint>
#include <vector>

#include "model/gguf_model.h"
#include "model/shard.h"
#include "planning/model_data.h"

namespace model {

// A node's graphs of model g split over P nodes (Hparams::can_split) as sp says with a KV cache of n_ctx positions,
// steps of a prompt's chunks of `tokens` tokens and decode steps: a table for each group of ranks whose shares of every
// tensor are alike (one when P divides every tensor evenly). Measured once a model, P, n_ctx and tokens in a process.
std::vector<planning::GraphTable> graph_tables(const GgufModel &g, int P, const Splits &sp, int n_ctx, int tokens);

// The graph of a node's rows of the head, `rows` of them, on a token's input (Runner::compute_head, which keeps it):
// its metadata and buffer. Measured once a model and rows count in a process.
uint64_t head_graph_bytes(const GgufModel &g, int64_t rows);

class Runner;
struct KvCache;
struct Sizing;
struct StepToSize {
	int first_position = 0, token_count = 0;
	bool skips_head = false;  // StepInput::skips_head
};
// Adds to `sizing` the graphs of the step (Runner::size_step) on a KV cache with no data
void size_step_at(Runner &runner, KvCache &kv_cache, Sizing &sizing, const StepToSize &step);

}  // namespace model
