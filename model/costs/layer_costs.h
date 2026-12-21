// What a node of a layout holds of the model, by layer, and the division of the layers among the stages by it. A
// node holds its share of its stage's layers (split_ranges), its shard's rows of the head, a request's state of those
// layers, a step's graphs (graph_sizes.h) and, while it loads, the loader's buffers; the tables are in its storage.
// divide_layers divides the layers so that a prompt goes as fast as it can within a node's memory, its time reckoned by
// the device's memory and the network (splits.h, which also chooses what of a layer is split); the runtime
// (runtime/node/budget.h) and model-info take it from here.
#pragma once
#include <cstdint>
#include <vector>

#include "model/costs/graph_sizes.h"
#include "model/costs/splits.h"
#include "model/gguf_model.h"
#include "model/model.h"
#include "model/weights.h"

namespace model {

// What one of P nodes holds of each layer and of the head, the most of the P ranks (of the head's rows, of the S
// shards), split as chosen (choose_splits)
struct ModelCosts {
	struct CostItem {
		uint64_t held = 0;	// weights in the node's memory
		uint64_t experts = 0;	// ... of which the routed experts
		uint64_t read = 0;	// bytes a token reads of them: all but the routed experts, and n_used /
					// n_expert of those (a node's share of a token's experts, on average)
		uint64_t kv_cache = 0;	// a request's KV cache, of the context the costs are for
		bool attention = false;	// an attention layer (not recurrent): its graphs differ with the cells it reads
		double allreduce_ms = 0;	// what a step of a chunk of it waits at its all-reduces (model/step/stage_plan.h;
						// none with P = 1: a partial sum is the value)
		LoadBuffers load;	// the largest load buffers of its tensors (CPU_REPACK taken where it may go)
	};
	int P = 1, n_ctx = 0;
	int tokens = 1;			// a step's most (a prompt's chunk: chunk_len)
	Speeds speeds;			// what its times are reckoned by
	Splits splits;			// what of a layer is split (choose_splits)
	uint64_t sum_token = 0;		// the values a node sends: the mixer's or the experts' partial sum a token (n_embd
					// floats; model/step/stage_plan.h: AllreduceSpec)
	uint64_t sum_most_token = 0;	// ... a layer's largest all-reduce's value (the FFN's input: n_embd + n_expert floats)
	uint64_t sums_token = 0;	// ... a layer's all-reduces' values together (but the PLE layer's own)
	int allreduces_layer = 0;	// ... and how many they are
	uint64_t ple_sum_token = 0;	// ... the PLE layer's own all-reduce's value, on its stage (SubgraphKind::ple: with P > 1)
	uint64_t partial_most_token = 0;	// ... a layer's largest partial sum (the mixer's: n_embd floats; a node's
						// share of the FFN's input is n_embd / P and the logits)
	uint64_t hand_token = 0;	// ... what a stage hands on a token (its residual streams, hc x n_embd floats; with
					// P > 1 but the handoff's sum, the FFN's inject besides: handed_floats)
	uint64_t handoff_token = 0;	// ... a partial sum of the handoff, and its sum, a token (none with P = 1)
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
	int requests = 1;		// computed at once: each has a KV cache of its own, and the graphs on it
	std::vector<CostItem> layer;	// by layer
	CostItem head_rows;			// a node's rows of the head (output.weight's), on every stage
	CostItem head_mix;			// the head's mix (output_hc_*), on the last stage
	std::vector<int64_t> ple_layers;
	uint64_t embd_table = 0, ple_table = 0;	// the tables' bytes: in the storage of the nodes with layer 0, the
						// PLE layer
	int n_layer() const { return (int)layer.size(); }
};
// of the model g's tensors, for P nodes a stage of S shards in all (G P) and a state of n_ctx positions, the times by v;
// dies unless the model splits so
ModelCosts model_costs(const GgufModel &g, int P, int S, int n_ctx, int tokens, const Speeds &v);

// What a node of a stage of layers [a, b) holds (its rows of the head, and the head's mix if b is the last layer's
// end)
struct StageCost {
	int layers = 0;
	uint64_t held = 0, experts = 0, read = 0, tables = 0;
	uint64_t kv_cache = 0, kv_caches = 0;	// a request's, and those of the requests computed at once
	bool ple = false;		// it holds the PLE layer
	uint64_t scratch = 0;		// scratch_bytes
	uint64_t graphs_need = 0;	// graphs_kept, of each request computed at once: what their states' graphs take at most
	uint64_t graphs = 0;		// ... at most the cap (graph_cap): what the budget charges
	LoadBuffers load;
};

// What one state's kept graphs take at most (graph_cache.h), of a node of layers [a, b): every graph that may be
// built of one kind of step, a prompt's chunks or decode steps, and of one shape, at the longest context, each as
// measured (graph_sizes.h). The most of a group of ranks alike. The cache's cap bounds it (StageCost::graphs).
uint64_t graphs_kept(const ModelCosts &c, int a, int b);

// What a step takes besides the kept graphs (model/run/graph_cache.h, GraphStats): the Runner's scratch, a graph's
// metadata and allocator buffer as it is built, one graph refused by the cache's cap, the values carried between
// graphs (CarryBuffer), its table rows (model/run/row_reader.h) and its rows of the head (head_graph).
uint64_t scratch_bytes(const ModelCosts &c, int a, int b);

// The page tables of a process holding `mapped` bytes: 8 bytes a page of 4 KiB, and 72 KiB besides.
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

// G stages of contiguous layers, at least one each, split as c is. Of the divisions whose heaviest node (node_peak)
// fits memory (bytes), or with none given (0) or none fitting, of those whose heaviest node is as light as it can be:
// the slowest stage's pace at a chunk (what its memory takes to read what a chunk reads a token, and what its step
// waits at the all-reduces, CostItem::allreduce_ms) as fast as it can be; then the stage that reads most a token of a
// chunk reading as little as it can; then the heaviest node as light as it can be; then those reads as even as they
// can be; then the one whose last stage begins earliest, then the stage before it, and so on. Throws if G is not 1 to
// n_layer.
Stages divide_layers(const ModelCosts &c, int G, const MemoryOverhead &b, uint64_t memory = 0);

}	// namespace model
