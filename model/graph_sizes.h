// What a node's graphs take, measured rather than bounded: each graph a step builds is built as the step builds it,
// by a Runner sizing graphs (model/runner.h, Sizing) on the model's metadata alone (Model::describe), and sized by
// ggml's allocator as the step's allocates it. So what the budget charges for a node's graphs (model/budget.h:
// graphs_kept, scratch_bytes) is what they take, whatever they hold, and stays so as the graphs change: there is no
// bound by mechanism to keep up with them.
//
// Measured for steps of each kind, a prompt's chunk of `tokens` tokens and a decode step, at the longest context: the
// steps whose last position is in the state's last 256 cells (all of which attention then reads: kv_cells), of each
// count of QSA's pooled blocks they have (a shape: graph_cache.h, GraphKey) and of each count of blocks they complete
// (n_new); with each count of the node's experts a token (graph C, 0 to the most a token has on the node), and the
// last graph with and without the head's input. With split layers (P > 1) every layer's graphs are their own, so
// they are measured once a layer (on the whole model's layers, and each layer's first graph again as a stage's
// first: its input the stage before's) and a stage's are their sum; with whole layers (P = 1) a step is one graph
// over the stage's layers, measured for every range of layers.
#pragma once
#include <cstdint>
#include <vector>

#include "model/gguf_model.h"

// Graphs as the budget counts them: what they take kept (their metadata and buffer, as GraphCache counts a kept
// graph: Built::bytes), summed; the largest of those; the largest buffer the Runner's scratch takes for one of them
// (its allocator places every graph, kept or not, and its buffer grows to the largest it has placed)
struct GraphAgg {
	uint64_t kept = 0, kept_most = 0, scratch_most = 0;
	void add(const GraphAgg &o);
	void graph(uint64_t kept_bytes, uint64_t scratch_buffer) { add({ kept_bytes, kept_bytes, scratch_buffer }); }
	bool operator==(const GraphAgg &o) const
	{
		return kept == o.kept && kept_most == o.kept_most && scratch_most == o.scratch_most;
	}
};

// A split layer's graphs (model/runner.h, LayerGraph): the one that opens it (the PLE graph on the PLE layer split,
// else ATTN_MIX) as a stage's first layer (its input the token's embedding on layer 0, else the stage before's) and
// as another (the layer before's combine), and the rest, graph C once for each count of the node's experts a token
struct LayerGraphs {
	GraphAgg open_first, open_inner, rest;
	bool operator==(const LayerGraphs &o) const
	{
		return open_first == o.open_first && open_inner == o.open_inner && rest == o.rest;
	}
};

// Split layers' graphs of a step of one shape completing one count of QSA blocks: by layer, and the last graph
// without and with the head's input (a stage but the last never has it)
struct StepGraphs {
	std::vector<LayerGraphs> layer;
	GraphAgg last[2];
};

// A node's graphs, of P nodes a layer and one rank's share
struct GraphTable {
	// P > 1: [kind][shape][QSA blocks]: of a kind (0 a prompt's chunk, 1 a decode step), the shapes of its steps at the
	// longest context, each with the counts of blocks they complete, in rising order
	std::vector<std::vector<StepGraphs>> split[2];
	// P = 1: [kind][a][b]: a stage of layers [a, b)'s one graph a step: kept, what a state's take at most (of a shape,
	// each count of blocks completed, on the last stage a chunk's with and without the head), and the largest
	std::vector<std::vector<GraphAgg>> whole[2];
	uint64_t carry = 0;	// what a step that keeps no graphs carries between them (P > 1: Carry), its buffer
};

// A node's graphs of model g split over P nodes (Hparams::splits) with a state of ctx positions, steps of a prompt's
// chunks of `tokens` tokens and decode steps: a table for each group of ranks whose shares of every tensor are
// alike (one when P divides every tensor evenly). Measured once a model, P, ctx and tokens in a process.
std::vector<GraphTable> graph_tables(const GgufModel &g, int P, int ctx, int tokens);

// The graph of a node's rows of the head, `rows` of them, on a token's input (Runner::head, which keeps it): its
// metadata and buffer. Measured once a model and rows count in a process.
uint64_t head_graph_bytes(const GgufModel &g, int64_t rows);

struct Runner;
struct State;
// A step of T tokens from n_past on r, which sizes graphs (Runner::sizing), on st (a state with no data), with or
// without the head's input: with an exchange that is never called if the node's layers are split (as a node's)
void sized_step(Runner &r, State &st, int n_past, int T, bool skip_head);
