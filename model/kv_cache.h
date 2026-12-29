// A node's state of one sequence on the layers it holds (a KV cache): its tensors, as a Model's shard has them.
// Runner::run_step writes it (runner.cpp on the order).
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "common/indexed_vector.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "model/hparams.h"
#include "model/shard.h"

namespace model {

struct Model;
struct KvCache;

// A KV cache's tensors of layer il on a node (hl: with its share of the heads) of n_cells cells,
// made in ctx (no data): KvCache::init makes them so, and model/costs/layer_costs.h counts a KV cache's bytes by them
struct LayerCache {
	ggml_tensor *conv = nullptr, *ssm = nullptr, *k = nullptr, *v = nullptr, *idx_raw = nullptr,
		    *idx_pool = nullptr, *ple_hist = nullptr;
	static constexpr int max_tensors = 7;  // tensors a layer's state has, at most
};
LayerCache layer_cache(ggml_context *ctx, const ShardHparams &hl, int il, int n_cells);
// What KvCache::save writes of such a layer's tensors after steps of n positions in all: `whole` bytes whatever n is,
// and at the most `per_position` more for each position. The pooled keys get a row for every kpool positions: a
// position's share of it is rounded up.
struct SavedBytes {
	size_t whole = 0, per_position = 0;
};
SavedBytes saved_bytes(const LayerCache &layer, int kpool);
// llama.cpp pads the cells that attention reads to a multiple of this many: so are a KV cache's cells, and those of
// them that a step reads (kv_cells, model/step/inputs.h). From 512 on a decode step splits them over the threads, so
// the count must be llama.cpp's for the numbers to be.
constexpr int kv_cache_cell_multiple = 256;
// a KV cache's cells for a context of n positions
inline int kv_cache_cells(int n)
{
	return (n + kv_cache_cell_multiple - 1) / kv_cache_cell_multiple * kv_cache_cell_multiple;
}

// What keeps something made on a KV cache's tensors (a Runner's kept graphs, graph_cache.h): told when the
// KV cache goes away, so that nothing kept outlives it.
struct KvCacheWatch {
	virtual void on_destroyed(KvCache &kv) = 0;

protected:
	~KvCacheWatch() = default;
};

// State of one sequence on this node's layers.
struct KvCache {
	ggml_context *ctx = nullptr;
	ggml_backend_buffer_t buf = nullptr;
	common::IndexedVector<ggml_tensor *> conv, ssm, k, v;    // per layer, null where it does not apply
	common::IndexedVector<ggml_tensor *> idx_raw, idx_pool;  // QSA layers: raw indexer keys per cell, pooled keys
								 // per block (f16, as llama.cpp's indexer cache)
	ggml_tensor *ple_hist = nullptr;  // PLE conv history, if this node has the PLE layer
	std::vector<int32_t> tokens;      // tokens so far (PLE n-grams)
	int n_ctx = 0, n_past = 0;        // n_ctx: as kv_cache_cells gives it
	uint64_t id = 0;  // unique in the process: graphs kept for this KV cache's tensors are found by it
	KvCacheWatch *watch = nullptr;  // the Runner keeping graphs of its tensors, if one is: told as it goes away (in
					// the destructor)

	KvCache() = default;
	KvCache(const KvCache &) = delete;
	KvCache &operator=(const KvCache &) = delete;
	~KvCache();
	// For at least n_ctx positions (kv_cache_cells). be null: its tensors have no data, in no_data_buffer()
	// (weights.h), for a Runner that sizes graphs (Model::describe); such a KV cache is not cleared.
	void init(const Model &m, ggml_backend_t be, int n_ctx);
	void clear();

	// All of the state between two steps, for a KV cache of the same shard and as many cells to go on from (load):
	// the steps after it give the same bits there. Eight int32 (kv_cache.cpp), the tokens, then what the steps so
	// far have filled of each tensor.
	std::vector<char> save() const;
	// How many bytes save() gives after n positions whose tokens the steps were given.
	size_t saved_bytes(int n) const;
	// The state becomes the saved one. False, and nothing is changed: the bytes are not of such a KV cache.
	[[nodiscard]] bool load(std::span<const char> saved);

private:
	std::array<int32_t, 4> shard_ = {};  // first layer, last layer, P, rank
	int kpool_ = 0;                      // the cells of a row of idx_pool

	template <class F> void each_filled(int n, F &&visit) const;
	size_t saved_bytes(int n, size_t token_count) const;
};

}  // namespace model
