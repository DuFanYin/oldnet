// What a node of a stage holds of the model, and the division of the layers among the stages. A node holds its share of
// its stage's layers, its shard's rows of the output head, a request's KV cache of those layers, a step's graphs and,
// while it loads, the loader's buffers. The tables are in its storage.
#pragma once
#include <cstdint>
#include <optional>
#include <vector>

#include "planning/model_data.h"
#include "planning/speeds.h"

namespace planning {

// What a node of a stage of layers [first_layer, end_layer) holds, in bytes. Every stage has rows of the output head.
// The stage with the last layer also has the head's mix.
struct StageCost {
	int layers = 0;
	uint64_t weights = 0, experts = 0, read = 0, tables = 0;
	uint64_t kv_cache = 0;  // one request's
	bool ple = false;       // the stage has the PLE layer
	uint64_t scratch = 0;
	uint64_t graphs_needed = 0;               // what the kept graphs take at most (graphs_kept)
	uint64_t graphs = 0;                      // ... and at most the plan's cap: what the budget counts
	uint64_t load_read = 0, load_gather = 0;  // the loader's buffers: the largest of its layers', each
	uint64_t load_bytes() const { return load_read + load_gather; }
};

// The most that the kept graphs of one KV cache take on a node of layers [first_layer, end_layer): all graphs of one
// kind of step (a prompt's chunks or decode steps) and of one shape, at the longest context, as measured. It is the
// most over the groups of equal ranks. The cap is not applied here (StageCost::graphs).
uint64_t graphs_kept(const ModelData &data, int first_layer, int end_layer);

// What a step takes besides the kept graphs: a graph's metadata and buffer while it is built, one graph that the cache
// refused because of its cap, the values carried between graphs, its table rows, and the graph for its rows of the
// output head.
uint64_t scratch_bytes(const ModelData &data, int first_layer, int end_layer);

// The page tables of a process that maps `mapped` bytes: 8 bytes for each page of 4 KiB, and 72 KiB besides.
inline uint64_t page_tables(uint64_t mapped) { return mapped / 512 + (72u << 10); }
// graph_cap: the most bytes that the graphs kept for a KV cache may take (none: no cap). It is the plan's, not the
// model's.
StageCost stage_cost(const ModelData &data, int first_layer, int end_layer, std::optional<uint64_t> graph_cap = {});

// What a node takes besides the items of StageCost, in bytes (planning/budget.h). per_layer: the values it keeps for
// each layer while it runs. ple: the values of the PLE layer's own all-reduce. running, loading: everything else in
// that phase.
struct MemoryOverhead {
	uint64_t per_layer = 0, ple = 0, running = 0, loading = 0;
};
// The most memory a node takes: the larger of running and loading, each with its page tables.
uint64_t node_peak(const StageCost &cost, const MemoryOverhead &overhead);

// Milliseconds that a step of one chunk (ModelData::tokens) waits at the all-reduces of that layer.
double allreduces_ms(const ModelData &data, int layer, const Speeds &speeds);

// Divides the layers into G contiguous stages of at least one layer. Returns each stage's first layer, then the number
// of layers (G + 1 entries). memory: a node's, in bytes (0: unknown). Throws if G is not 1 to n_layer.
//
// It looks at the divisions whose heaviest node (node_peak) fits the memory. If the memory is unknown or no division
// fits, it looks at those whose heaviest node is as light as it can be. Of these it takes, in this order of preference,
// the one with
// - the fastest slowest stage at a chunk (reading memory and waiting at the all-reduces);
// - the fewest bytes read a token by the stage that reads most;
// - the lightest heaviest node;
// - the most even reads;
// - the last stage that begins earliest, then the stage before it, and so on.
std::vector<int> divide_layers(const ModelData &data, int G, const MemoryOverhead &overhead, const Speeds &speeds,
	std::optional<uint64_t> graph_cap = {}, uint64_t memory = 0);

}  // namespace planning
