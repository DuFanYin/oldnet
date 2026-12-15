// What a node of a layout holds of the model, by layer, and the division of the layers among the stages by it.
//
// A node of stage g of G stages of P nodes holds its share of the stage's layers (split_ranges), its shard's rows of
// the head (head_rows: V / (G P) of them) and on the last stage the head's mix: its weights, as Weights::load allocates them (held_bytes), a
// request's state of those layers (layer_state), a step's graphs as they are built and allocated (measured:
// graph_sizes.h), and while it loads, the loader's buffers (load_buffers). The
// tables a step reads a few rows of (tables.h) are in its storage, not its memory: they are counted as what it
// stores, and neither as memory nor as what a token reads.
//
// divide_layers divides the layers among the stages so that a prompt goes as fast as it can within a node's
// memory, the hard limit: of the divisions whose heaviest node fits it, the one whose slowest stage at a chunk is
// as fast as it can be (a prompt goes through the stages as a pipeline: its slowest stage sets the pace; in
// decode the stages go one after another and a token's time is their sum, the same however the layers are
// divided). With no memory given, the question is the least a layout needs: of the divisions whose heaviest
// node is as light as it can be, the fastest. The runtime (runtime/node/budget.h), model-info and the analysis
// (src/analysis/layouts.py) all take it from here.
#pragma once
#include <cstdint>
#include <vector>

#include "model/cost/graph_sizes.h"
#include "model/gguf_model.h"
#include "model/model.h"
#include "model/weights.h"

namespace model {

// What one of P nodes holds of each layer and of the head, the most of the P ranks (of the head's rows, of the S
// shards)
struct ModelCosts {
	struct CostItem {
		uint64_t held = 0;	// weights in the node's memory
		uint64_t experts = 0;	// ... of which the routed experts
		uint64_t read = 0;	// bytes a token reads of them: all but the routed experts, and n_used /
					// n_expert of those (a node's share of a token's experts, on average)
		uint64_t state = 0;	// a request's state, of the context the costs are for
		bool attention = false;	// an attention layer (not recurrent): its graphs differ with the cells it reads
		int allreduces = 0;	// the all-reduces a step of it waits at (model/stage_plan.h; none with P = 1:
					// a partial sum is the value)
		LoadBuffers load;	// the largest load buffers of its tensors (CPU_REPACK taken where it may go)
	};
	int P = 1, n_ctx = 0;
	int tokens = 1;			// a step's most (a prompt's chunk: chunk_len)
	uint64_t sum_token = 0;		// the values a node sends: the mixer's or the experts' partial sum a token (n_embd
					// floats; model/stage_plan.h: AllreduceSpec)
	uint64_t sum_most_token = 0;	// ... a layer's largest all-reduce's value (the FFN's input: n_embd + n_expert floats)
	uint64_t sums_token = 0;	// ... a layer's all-reduces' values together (but the PLE layer's own)
	uint64_t ple_sum_token = 0;	// ... the PLE layer's own all-reduce's value, on its stage (SubgraphKind::PLE: with P > 1)
	uint64_t partial_most_token = 0;	// ... a layer's largest partial sum (the mixer's: n_embd floats; a node's
						// share of the FFN's input is n_embd / P and the logits)
	uint64_t hand_token = 0;	// ... what a stage hands on a token (its residual streams, hc x n_embd floats)
	uint64_t embd_token = 0;	// a token's embedding (n_embd floats)
	uint64_t graph_meta = 0;	// the metadata of a graph as it is built (Runner's scratch: runner.h)
	// a step's graphs, measured (graph_sizes.h): a table for each group of ranks alike; and the graph of a node's
	// rows of the head, which the Runner keeps beside them (the most rows of the S shards')
	std::vector<GraphTable> graphs;
	uint64_t head_graph = 0;
	uint64_t rows_embd = 0, rows_ple = 0;	// a step's table rows a token, as read and as floats (StepRun)
	uint64_t rows_raw_embd = 0, rows_raw_ple = 0;	// ... as read alone (one buffer for both tables)
	uint64_t rows_ids_embd = 0, rows_ids_ple = 0;	// ... their ids (the next chunk's, read ahead with its rows)
	uint64_t graph_cap = UINT64_MAX;	// the plan's cap on the graphs kept (UINT64_MAX: none)
	std::vector<CostItem> layer;	// by layer
	CostItem head_rows;			// a node's rows of the head (output.weight's), on every stage
	CostItem head_mix;			// the head's mix (output_hc_*), on the last stage
	std::vector<int64_t> ple_layers;
	uint64_t embd_table = 0, ple_table = 0;	// the tables' bytes: in the storage of the nodes with layer 0, the
						// PLE layer
	int n_layer() const { return (int)layer.size(); }
};
// of the model g's tensors, for P nodes a stage of S shards in all (G P) and a state of n_ctx positions; dies unless
// the model splits so
ModelCosts model_costs(const GgufModel &g, int P, int S, int n_ctx, int tokens);

// What a node of a stage of layers [a, b) holds (its rows of the head, and the head's mix if b is the last layer's
// end)
struct StageCost {
	int layers = 0;
	uint64_t held = 0, experts = 0, read = 0, state = 0, tables = 0;
	bool ple = false;		// it holds the PLE layer
	uint64_t scratch = 0;		// scratch_bytes
	uint64_t graphs_need = 0;	// graphs_kept: what one state's graphs take at most
	uint64_t graphs = 0;		// ... at most the cap (graph_cap): what the budget charges
	LoadBuffers load;
};

// What one state's kept graphs take at most (graph_cache.h), of a node of layers [a, b): a state keeps the graphs
// of the shape of its last step, so of one kind at a time, a prompt's chunks (tokens) or decode steps (one token),
// at the longest context. Of a kind and shape, every graph that may be built, all of which it may hold at once (the
// cache drops none of a shape for another): each layer's (EXPERTS for each count of the node's experts a token: each
// is a graph of its own), the stage's first layer's opening graph taking its input, every graph again for each count
// of QSA blocks its steps complete (on a stage with an attention layer; a stage with none has one shape), and on the
// last stage the last graph with and without the head (a prompt's chunks skip it but the last one; a decode step's
// with it). Each as measured (graph_sizes.h: its metadata and buffer). The cache holds no more than its cap: a graph that would go over it is
// not kept, and once one state's graphs of a kind would, that kind is kept no more (GraphCache::keep, begin). So a
// node holds at most the smaller of the two (StageCost::graphs). The most of a group of ranks alike.
uint64_t graphs_kept(const ModelCosts &c, int a, int b);

// What a step takes besides the kept graphs (model/run/graph_cache.h, GraphStats): the Runner's scratch, the metadata
// of a graph as it is built (graph_meta) and its allocator's buffer, which places every graph, kept or not, and grows
// to the largest it has placed (of any kind of step); one graph built to be kept and refused beside the cache's cap,
// run once (the largest of them, its metadata and buffer); the values a step that keeps none carries between its
// graphs (CarryBuffer); its
// table rows (those of a step's tokens as read, one buffer for both tables, and as floats, and the next chunk's read
// ahead with their ids: model/run/row_reader.h, RowReader, one); and the graph of its rows of the head, which the
// Runner keeps (head_graph). Each graph as measured (graph_sizes.h).
uint64_t scratch_bytes(const ModelCosts &c, int a, int b);

// The page tables of a process holding `mapped` bytes: 8 bytes a page of 4 KiB, and 72 KiB besides (their upper
// levels, the code's, the stacks'). memory.stat's pagetables, measured with pad-bench at 100 MiB to 5.3 GiB: this
// within 0.01 MiB.
inline uint64_t page_tables(uint64_t mapped)
{
	return mapped / 512 + (72u << 10);
}
StageCost stage_cost(const ModelCosts &c, int a, int b);

// What a node takes besides its weights, state, scratch, page tables and the loader's buffers: per layer of its
// stage while it runs (the values it keeps of them), on the PLE layer's stage the values of its own all-reduce, and
// in all while it runs and while it loads (runtime/node/budget.h). A node's memory at most: the larger of running and
// loading, each with its page tables.
struct MemoryOverhead {
	uint64_t per_layer = 0, ple = 0, running = 0, loading = 0;
};
uint64_t node_peak(const StageCost &s, const MemoryOverhead &b);

// G stages of contiguous layers, at least one each. Of the divisions whose heaviest node (node_peak) fits memory
// (bytes), or with none given (0) or none fitting, of those whose heaviest node is as light as it can be: the
// slowest stage's pace at a chunk as fast as it can be, a stage's pace the all-reduces its chunk step waits at
// (CostItem::allreduces); then the stage that reads most a token of a chunk (a chunk skips the head) reading as little
// as it can; then the heaviest node as light as it can be; then those reads as even as they can be (the least sum
// of their squares); if several divisions do all four, the one whose last stage begins earliest, then the stage
// before it, and so on. Dies if G is not 1 to n_layer.
//
// The pace: a stage's chunk step is mostly its all-reduces and its products. At 20 x 16 emulated a stage of two
// layers took 226-259 ms a chunk step, 84-107 of it computing and the rest at its twelve all-reduces
// (docs/results/fewest-nodes.md); every layer has six, the PLE layer one more (P > 1), and what a stage computes is
// mostly its products, which the next measure counts. Both are counted, not measured: the PLE layer, whose table's
// rows are read ahead of the chunk that wants them and whose convolution is an op of its own (ModelOps::ple_conv), costs a
// stage its one all-reduce more and its products' reads. With one node a layer (P = 1) a step waits at none, and
// the reads alone pace it.
Stages divide_layers(const ModelCosts &c, int G, const MemoryOverhead &b, uint64_t memory = 0);

}	// namespace model
