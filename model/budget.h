// What a node of a layout holds of the model, by layer, and the division of the layers among the stages by it.
//
// A node of stage g of G stages of P nodes holds its share of the stage's layers (split_cut), its shard's rows of
// the head (head_rows: V / (G P) of them) and on the last stage the head's mix: its weights, as Weights::load allocates them (held_bytes), a
// request's state of those layers (layer_state), and while it loads, the loader's buffers (load_buffers). The
// tables a step reads a few rows of (tables.h) are in its storage, not its memory: they are counted as what it
// stores, and neither as memory nor as what a token reads.
//
// divide_layers divides the layers among the stages so that a prompt goes as fast as it can within a node's
// memory, the hard limit: of the divisions whose heaviest node fits it, the one whose slowest stage at a chunk is
// as fast as it can be (a prompt goes through the stages as a pipeline: its slowest stage sets the pace; in
// decode the stages go one after another and a token's time is their sum, the same however the layers are
// divided). With no memory given, the question is the least a layout needs: of the divisions whose heaviest
// node is as light as it can be, the fastest. The runtime (runtime/budget.h), model-info and the analysis
// (src/analysis/layouts.py) all take it from here.
#pragma once
#include <cstdint>
#include <vector>

#include "model/gguf_model.h"
#include "model/model.h"
#include "model/weights.h"

// What one of P nodes holds of each layer and of the head, the most of the P ranks (of the head's rows, of the S
// shards)
struct ModelCosts {
	struct Part {
		uint64_t held = 0;	// weights in the node's memory
		uint64_t experts = 0;	// ... of which the routed experts
		uint64_t read = 0;	// bytes a token reads of them: all but the routed experts, and n_used /
					// n_expert of those (a node's share of a token's experts, on average)
		uint64_t state = 0;	// a request's state, of the context the costs are for
		uint64_t recurrent = 0;	// ... of which what the layer's graph copies whole (conv, ssm: graph_a)
		uint64_t mixer_token = 0;	// a token's outputs of the mixer's projections on the node (graph_a)
		bool qsa = false;	// a QSA layer (attention with an indexer): its graphs take the pooled keys
		LoadBuffers load;	// the largest load buffers of its tensors (CPU_REPACK taken where it may go)
	};
	int P = 1, ctx = 0;
	int tokens = 1;			// a step's most (a prompt's chunk: chunk_len)
	uint64_t act_token = 0;		// the activations a graph holds a token (scratch_bytes)
	uint64_t sum_token = 0;		// the values a node sends: the mixer's or the experts' partial sum a token (n_embd
					// floats; model/runner.h: allreduce_floats)
	uint64_t sum_most_token = 0;	// ... a layer's largest all-reduce's value (the FFN's input: n_embd + n_expert floats)
	uint64_t sums_token = 0;	// ... a layer's all-reduces' values together (but the PLE layer's own)
	uint64_t ple_sum_token = 0;	// ... the PLE layer's own all-reduce's value, on its stage (AR_PLE: with P > 1)
	uint64_t partial_most_token = 0;	// ... a layer's largest partial sum (the mixer's: n_embd floats; a node's
						// share of the FFN's input is n_embd / P and the logits)
	uint64_t hand_token = 0;	// ... what a stage hands on a token (its residual streams, hc x n_embd floats)
	uint64_t graph_meta = 0;	// the metadata of a graph as it is built (Runner's scratch: runner.h)
	// a step's graphs (graph_a and the rest below), what a token takes in them by mechanism:
	uint64_t expert_token = 0;	// one of its experts on the node: its FFN's three products and its output
	uint64_t shared_token = 0;	// the shared expert's rows on the node and the experts' sum
	uint64_t route_token = 0;	// the router's choice of the summed logits (graph R): its probabilities, their order,
					// the chosen ones' weights
	uint64_t head_token = 0;	// the head's input (the last graph's, on the last stage): the mix of a token's
					// residual streams (output_hc_*), bounded as a layer's mixes (act_token)
	uint64_t head_graph = 0;	// the head's rows' graph (Runner::head, kept beside the others): its metadata,
					// a token's input, its quantized copy and the node's logits
	uint64_t combine_token = 0;	// the last graph's residual combine: its weights a token, as a sigmoid and doubled
					// (G::hc_combine)
	uint64_t embd_token = 0;	// layer 0's: a token's embedding
	uint64_t qsa_fixed = 0, qsa_token = 0;	// a QSA layer's: its pooled keys and their inputs at the longest
						// context, and per token its mask and the blocks' scores
	uint64_t mask_token = 0;	// another attention layer's: its mask a token (state_cells(ctx) cells)
	uint64_t ple_fixed = 0;		// the PLE layer's: its history, (k - 1) x ngram positions, which the graph holds
					// with the step's tokens (G::with_history; the next step's goes to the state)
	uint64_t rows_embd = 0, rows_ple = 0;	// a step's table rows a token, as read and as floats (StepRun)
	uint64_t rows_raw_embd = 0, rows_raw_ple = 0;	// ... as read alone (one buffer for both tables)
	int mx_most = 0;		// a node's experts a token at most: graph C's variants, 0 (if shared) to this
	bool shared = false;		// a shared expert: graph C runs with none of the node's experts too
	int kpool = 1;			// QSA's cells a pooled block: a step's graphs are of how many it completes
	uint64_t graph_cap = UINT64_MAX;	// the plan's cap on the graphs kept (UINT64_MAX: none)
	std::vector<Part> layer;	// by layer
	Part head_rows;			// a node's rows of the head (output.weight's), on every stage
	Part head_mix;			// the head's mix (output_hc_*), on the last stage
	std::vector<int64_t> ple_layers;
	uint64_t embd_table = 0, ple_table = 0;	// the tables' bytes: in the storage of the nodes with layer 0, the
						// PLE layer
	int n_layer() const { return (int)layer.size(); }
};
// of the model g's tensors, for P nodes a stage of S shards in all (G P) and a state of ctx positions; dies unless
// the model splits so
ModelCosts model_costs(const GgufModel &g, int P, int S, int ctx, int tokens);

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

// A step's graphs (model/runner.h: Runner::layers), by mechanism: with split layers (P > 1), seven a layer (and the
// PLE layer's one more) and one more; with whole layers, one. A graph's buffer at most, of a step of T tokens (graph_a and the rest), by what it
// holds at once: four of a token's residual streams (act_token: the hyper-connections' mixes and combines); in
// the attention mix's graph the PLE rows and history (on the PLE layer) and a token's embedding (layer 0); in
// graph A, the mixer's projections (mixer_token), the recurrent state copied whole (a recurrent layer's) or the
// pooled keys, mask and scores (a QSA layer's, at the longest context); in graph R, the FFN's summed input and the router's choice of its logits;
// in graph C, its input, a token's experts (mx of them on the node) and the shared expert's rows; in the last,
// the residual stream, the partial sum, the combine's weights and on the last stage the head's input. Measured with
// pad-bench --graphs, every graph kept after every step of 8 layouts at 1 to 2048 positions (14 x 16's first,
// second and last stages, 24 x 8's layers 11-12, layers 11-12 at 1, 2 and 16 nodes, 2 x 2's last; 76708 in all,
// the head's graph among them): each within these; graph C with the shared expert alone and the last graph of a
// decode step off the last stage exactly, the rest by 1.6% (whole layers at P = 1) or more, the head's graph by
// 3.1% (2 x 2's, V/4 rows), the last stage's last graph by 21.4% (its head input bounded as the mixes).
constexpr uint64_t PLE_TOKEN = 165u << 10;	// the PLE layer's graph a token (its rows' products, measured)
uint64_t graph_attn_mix(const ModelCosts &c, int il, int T);
uint64_t graph_ple(const ModelCosts &c, int il, int T);	// as its layer's attention mix's, which holds more of it
uint64_t graph_attn_in(const ModelCosts &c, int T);
uint64_t graph_a(const ModelCosts &c, int il, int T);
uint64_t graph_ffn_mix(const ModelCosts &c, int T);
uint64_t graph_b(const ModelCosts &c, int T);
uint64_t graph_r(const ModelCosts &c, int T);
uint64_t graph_c(const ModelCosts &c, int T, int mx);
uint64_t graph_last(const ModelCosts &c, int T, bool head);
uint64_t graph_whole(const ModelCosts &c, int a, int b, int T, bool head);	// P = 1: the step's one graph

// A kept graph's metadata at most (Built::mem: its tensors and nodes): graph A's (up to 100 nodes) and the
// others' (up to 31). Measured: 45600 and 16832 bytes at most.
constexpr uint64_t KEPT_META_A = 48u << 10, KEPT_META = 24u << 10;

// What one state's kept graphs take at most (graph_cache.h): a state keeps the graphs of the shape of its last
// step, so of one kind at a time: a prompt's chunks (tokens) or decode steps (one token), at the longest context.
// Of a kind, every graph that may be built, all of which it may hold at once (the cache drops none of a shape for
// another): graph C for each count of the node's experts a token (0 or 1 to mx_most: each is a graph of its own),
// every graph again for each count of QSA blocks a step may complete (a decode step one or none; a chunk one
// count, or two if its tokens are not a multiple of a block), and on the last stage the last graph with and
// without the head (a prompt's chunks skip it but the last one). With whole layers (P = 1), the step's one graph
// of each. The cache holds no more than its cap: a graph that would go over it is not kept, and once one state's
// graphs of a kind would, that kind is kept no more (GraphCache::keep, begin). So a node holds at most the
// smaller of the two (StageCost::graphs).
uint64_t graphs_kept(const ModelCosts &c, int a, int b);

// What a step takes besides the kept graphs (model/runner.h, GraphStats): the Runner's scratch, the metadata of a
// graph as it is built (graph_meta) and the allocator's buffer of the largest graph not kept; one graph built to
// be kept and refused beside the cache's cap, run once, as large; and its table rows (StepRun: those of a step's
// tokens as read, one buffer for both tables, and as floats); and the graph of its rows of the head, which the
// Runner keeps (head_graph). The largest graph: of the graphs above, of a prompt's chunk or a decode step.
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
// in all while it runs and while it loads (runtime/budget.h). A node's memory at most: the larger of running and
// loading, each with its page tables.
struct Besides {
	uint64_t per_layer = 0, ple = 0, running = 0, loading = 0;
};
uint64_t node_peak(const StageCost &s, const Besides &b);

// A stage's pace at a chunk, in layers: a layer's chunk step is mostly its six all-reduces and its products, about
// the same in every layer (127 ms at 14 x 16 emulated); the PLE layer's adds its table's rows read from storage, its
// convolution and its all-reduce (about 0.85 of a layer at 14 x 16, a chunk of 8: 16 rows a token, 65 ms; 38 ms;
// 12 ms), and counts as two.
constexpr uint64_t PACE_LAYER = 1, PACE_PLE = 1;

// G stages of contiguous layers, at least one each. Of the divisions whose heaviest node (node_peak) fits memory
// (bytes), or with none given (0) or none fitting, of those whose heaviest node is as light as it can be: the
// slowest stage's pace at a chunk (PACE_LAYER, PACE_PLE) as fast as it can be; then the stage that reads most a
// token of a chunk (a chunk skips the head) reading as little as it can; then the heaviest node as light as it can
// be; then those reads as even as they can be (the least sum of their squares); if several divisions do all four,
// the one whose last stage begins earliest, then the stage before it, and so on. Dies if G is not 1 to n_layer.
Stages divide_layers(const ModelCosts &c, int G, const Besides &b, uint64_t memory = 0);
