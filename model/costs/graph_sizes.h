// What a node's graphs take, measured: each graph a step builds, built by a Runner sizing graphs (model/run/runner.h,
// Sizing) on the model's metadata alone and sized by ggml's allocator, for model/costs/layer_costs.h's budget. Measured
// for a prompt's chunk and a decode step at the longest context, of every shape, count of QSA blocks completed and
// count of the node's experts a token; once a layer, a stage's graphs being its layers' sum.
// input the stage before's) and a stage's are their sum.
#pragma once
#include <cstdint>
#include <vector>

#include "model/gguf_model.h"
#include "model/shard.h"

namespace model {

// Graphs as the budget counts them: what they take kept (their metadata and buffer, as GraphCache counts a kept
// graph: BuiltGraph::bytes), summed; the largest of those; the largest buffer the Runner's scratch takes for one of them
// (its allocator places every graph, kept or not, and its buffer grows to the largest it has placed)
struct GraphTotals {
	uint64_t kept = 0, kept_most = 0, scratch_most = 0;
	void add(const GraphTotals &o);
	void graph(uint64_t kept_bytes, uint64_t scratch_buffer) { add({ kept_bytes, kept_bytes, scratch_buffer }); }
	bool operator==(const GraphTotals &o) const
	{
		return kept == o.kept && kept_most == o.kept_most && scratch_most == o.scratch_most;
	}
};

// A layer's graphs (model/step/stage_plan.h): the one that opens it (Subgraph::opens: the PLE graph on the PLE layer split,
// else ATTN_MIX) as a stage's first layer (its input the token's embedding on layer 0, else the stage before's) and
// as another (the layer before's combine), and the rest, EXPERTS once for each count of the node's experts a token
struct LayerGraphs {
	GraphTotals open_first, open_inner, rest;
	bool operator==(const LayerGraphs &o) const
	{
		return open_first == o.open_first && open_inner == o.open_inner && rest == o.rest;
	}
};

// A step's graphs of one shape completing one count of QSA blocks: by layer, and the last graph without and with the
// head's input (a stage but the last never has it)
struct StepGraphs {
	std::vector<LayerGraphs> layer;
	GraphTotals last[2];
};

// A node's graphs, of P nodes a layer and one rank's share
struct GraphTable {
	// [kind][shape][QSA blocks]: of a kind (0 a prompt's chunk, 1 a decode step), the shapes of its steps at the longest
	// context, each with the counts of blocks they complete, in rising order
	std::vector<std::vector<StepGraphs>> split[2];
	uint64_t carry = 0;	// what a step that keeps no graphs carries between them (CarryBuffer), its buffer
};

// A node's graphs of model g split over P nodes (Hparams::splits) as sp says with a state of n_ctx positions, steps of a prompt's
// chunks of `tokens` tokens and decode steps: a table for each group of ranks whose shares of every tensor are
// alike (one when P divides every tensor evenly). Measured once a model, P, n_ctx and tokens in a process.
std::vector<GraphTable> graph_tables(const GgufModel &g, int P, const Splits &sp, int n_ctx, int tokens);

// The graph of a node's rows of the head, `rows` of them, on a token's input (Runner::head, which keeps it): its
// metadata and buffer. Measured once a model and rows count in a process.
uint64_t head_graph_bytes(const GgufModel &g, int64_t rows);

struct Runner;
struct KvCache;
// A step of T tokens from n_past on r, which sizes graphs (Runner::sizing), on kv (a KV cache with no data), with or
// without the head's input: with an exchange that is never called if the node's layers are split (as a node's)
void sized_step(Runner &r, KvCache &kv, int n_past, int T, bool skip_head);

}	// namespace model
