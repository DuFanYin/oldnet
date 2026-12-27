// What a node's graphs take, measured: each graph a step builds, built by a Runner sizing graphs (model/run/runner.h,
// Sizing) on the model's metadata alone and sized by ggml's allocator, into the planning's tables of them
// (planning/model_data.h, GraphTable). Measured for a prompt's chunk and a decode step at the longest context, of every
// shape, count of QSA blocks completed and count of the node's experts a token; once a layer, a stage's graphs being
// its layers' sum. A layer's graphs (model/step/stage_plan.h): the one that opens it (Subgraph::opens: the PLE graph on
// the PLE layer split, else attn_mix) as a stage's first layer and as another, and the rest, experts once for each
// count of the node's experts a token.
#pragma once
#include <cstdint>
#include <vector>

#include "model/gguf_model.h"
#include "model/shard.h"
#include "planning/model_data.h"

namespace model {

// A node's graphs of model g split over P nodes (Hparams::splits) as sp says with a state of n_ctx positions, steps of
// a prompt's chunks of `tokens` tokens and decode steps: a table for each group of ranks whose shares of every tensor
// are alike (one when P divides every tensor evenly). Measured once a model, P, n_ctx and tokens in a process.
std::vector<planning::GraphTable> graph_tables(const GgufModel &g, int P, const Splits &sp, int n_ctx, int tokens);

// The graph of a node's rows of the head, `rows` of them, on a token's input (Runner::compute_head, which keeps it):
// its metadata and buffer. Measured once a model and rows count in a process.
uint64_t head_graph_bytes(const GgufModel &g, int64_t rows);

class Runner;
struct KvCache;
struct Sizing;
// The graphs of a step of T tokens from n_past on r (Runner::size_step), of kv (a KV cache with no data), with or
// without the head's input
void size_step_at(
	Runner &runner, KvCache &kv_cache, Sizing &sizing, int first_position, int token_count, bool skips_head);

}  // namespace model
