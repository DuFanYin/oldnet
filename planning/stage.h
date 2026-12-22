// What a node of a stage holds of the model, by the model's data (planning/model_data.h), and the division of the
// layers among the stages by it. A node holds its share of its stage's layers, its shard's rows of the head, a request's
// KV cache of those layers, a step's graphs and, while it loads, the loader's buffers; the tables are in its storage.
// divide_layers divides the layers so that a prompt goes as fast as it can within a node's memory, its time reckoned by
// the device's memory and the network (planning/speeds.h).
#pragma once
#include <cstdint>
#include <vector>

#include "planning/model_data.h"
#include "planning/speeds.h"

namespace planning {

// The caches a node keeps of its requests: a KV cache for each request computed at once, with the graphs on it, those
// within a cap (bytes; UINT64_MAX: none). The plan's, not the model's
struct Caches {
	int requests = 1;
	uint64_t graph_cap = UINT64_MAX;
};

// What a node of a stage of layers [a, b) holds (its rows of the head, and the head's mix if b is the last layer's
// end)
struct StageCost {
	int layers = 0;
	uint64_t held = 0, experts = 0, read = 0, tables = 0;
	uint64_t kv_cache = 0, kv_caches = 0;	// a request's, and those of the requests computed at once
	bool ple = false;		// it holds the PLE layer
	uint64_t scratch = 0;		// scratch_bytes
	uint64_t graphs_need = 0;	// graphs_kept, of each request computed at once: what their KV caches' graphs take at most
	uint64_t graphs = 0;		// ... at most the cap (Caches::graph_cap): what the budget charges
	uint64_t load_read = 0, load_gather = 0;	// the loader's buffers: the largest of its layers', each
	uint64_t load_bytes() const { return load_read + load_gather; }
};

// What one KV cache's kept graphs take at most, of a node of layers [a, b): every graph that may be built of one kind of
// step, a prompt's chunks or decode steps, and of one shape, at the longest context, each as measured. The most of a
// group of ranks alike. The cache's cap bounds it (StageCost::graphs).
uint64_t graphs_kept(const ModelData &c, int a, int b);

// What a step takes besides the kept graphs: the scratch, a graph's metadata and allocator buffer as it is built, one
// graph refused by the cache's cap, the values carried between graphs, its table rows and its rows of the head
// (ModelData::head_graph).
uint64_t scratch_bytes(const ModelData &c, int a, int b);

// The page tables of a process holding `mapped` bytes: 8 bytes a page of 4 KiB, and 72 KiB besides.
inline uint64_t page_tables(uint64_t mapped)
{
	return mapped / 512 + (72u << 10);
}
StageCost stage_cost(const ModelData &c, int a, int b, const Caches &k = {});

// What a node takes besides its weights, KV caches, scratch, page tables and the loader's buffers: per layer of its
// stage while it runs (the values it keeps of them), on the PLE layer's stage the values of its own all-reduce, and
// in all while it runs and while it loads (planning/budget.h). A node's memory at most: the larger of running and
// loading, each with its page tables.
struct MemoryOverhead {
	uint64_t per_layer = 0, ple = 0, running = 0, loading = 0;
};
uint64_t node_peak(const StageCost &s, const MemoryOverhead &b);

// What a step of a chunk (ModelData::tokens) of layer il waits at its all-reduces, ms, on the network of v
double allreduces_ms(const ModelData &c, int il, const Speeds &v);

// G stages of contiguous layers, at least one each: each stage's first layer, then the number of layers (G + 1). Of the
// divisions whose heaviest node (node_peak) fits memory (bytes), or with none given (0) or none fitting, of those whose
// heaviest node is as light as it can be: the slowest stage's pace at a chunk (what its memory takes to read what a
// chunk reads a token, and what its step waits at the all-reduces, allreduces_ms) as fast as it can be; then the stage
// that reads most a token of a chunk reading as little as it can; then the heaviest node as light as it can be; then
// those reads as even as they can be; then the one whose last stage begins earliest, then the stage before it, and so
// on. Throws if G is not 1 to n_layer.
std::vector<int> divide_layers(const ModelData &c, int G, const MemoryOverhead &b, const Speeds &v, const Caches &k = {},
			       uint64_t memory = 0);

}	// namespace planning
