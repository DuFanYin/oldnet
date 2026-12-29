// What a node of a stage holds of the model, and the division of the layers among the stages. A node holds its share of
// its stage's layers, its shard's rows of the output head, a request's KV cache of those layers, a step's graphs and,
// while it loads, the loader's buffers. The tables are in its storage.
#pragma once
#include <cstdint>
#include <optional>

#include "common/indexed_vector.h"
#include "planning/model_data.h"
#include "planning/speeds.h"
#include "protocol/base/settings.h"

namespace planning {

// What a node of a stage of layers [first_layer, end_layer) holds, in bytes. Every stage has rows of the output head.
// The stage with the last layer also has the head's mix.
struct StageCost {
	uint64_t layers = 0;  // how many
	uint64_t weights = 0, experts = 0, read = 0, tables = 0;
	uint64_t kv_cache = 0;  // one request's
	// What a snapshot has of it: at any position, and more for each position (ModelData::Item)
	uint64_t kv_saved = 0, kv_saved_position = 0;
	bool ple = false;  // the stage has the PLE layer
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

// What a snapshot's file begins with: how many bytes the saved state has.
using SavedStateLength = uint64_t;
// The size of a snapshot of a stage's KV cache as the protocol reckons it (protocol::ModelShape::StageShape): `fixed`
// bytes with no position filled, and `per_position` more for each. Its file has the saved state's length, the state
// (model::KvCache::save) and zeros up to this size: a tensor with a row for several positions saves a little less.
struct SnapshotBytes {
	uint64_t fixed = 0, per_position = 0;
	uint64_t at(int positions) const { return fixed + static_cast<uint64_t>(positions) * per_position; }
};
SnapshotBytes snapshot_bytes(const StageCost &cost);
// Puts into a stage's shape the sizes of what a storage holds of it: its weights and tables, and, of a group that takes
// snapshots, those too.
void set_stored_sizes(protocol::ModelShape::StageShape &shape, const StageCost &cost);
void set_snapshot_sizes(protocol::ModelShape::StageShape &shape, const StageCost &cost);
// What the compute side holds besides the KV cache while it makes one from a snapshot: the snapshot's state, of
// `positions` positions at the most (0: no snapshots). A state that it saved is in protocol::MemoryBudget::to_storage.
uint64_t snapshot_install_bytes(const StageCost &cost, int positions);

// What a node takes besides the items of StageCost, in bytes (planning/budget.h). per_layer: the values it keeps for
// each layer while it runs. ple: the values of the PLE layer's own all-reduce. running, loading: everything else in
// that phase. snapshot_positions: as for snapshot_install_bytes, which a running node takes too.
struct MemoryOverhead {
	uint64_t per_layer = 0, ple = 0, running = 0, loading = 0;
	int snapshot_positions = 0;
};
// The most memory a node takes: the larger of running and loading, each with its page tables.
uint64_t node_peak(const StageCost &cost, const MemoryOverhead &overhead);

// Milliseconds that a step of one chunk (ModelData::tokens) waits at the all-reduces of that layer.
double allreduces_ms(const ModelData &data, int layer, const Speeds &speeds);

// Divides the layers into G contiguous stages of at least one layer. Returns the division: each stage's first layer,
// then the number of layers (G + 1 entries). memory: a node's, in bytes (0: unknown). Throws if G is not 1 to n_layer.
//
// It looks at the divisions whose heaviest node (node_peak) fits the memory. If the memory is unknown or no division
// fits, it looks at those whose heaviest node is as light as it can be. Of these it takes, in this order of preference,
// the one with
// - the fastest slowest stage at a chunk (reading memory and waiting at the all-reduces);
// - the fewest bytes read a token by the stage that reads most;
// - the lightest heaviest node;
// - the most even reads;
// - the last stage that begins earliest, then the stage before it, and so on.
common::IndexedVector<int> divide_layers(const ModelData &data, int G, const MemoryOverhead &overhead,
	const Speeds &speeds, std::optional<uint64_t> graph_cap = {}, uint64_t memory = 0);

}  // namespace planning
