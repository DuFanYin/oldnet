// A node's state of one sequence on the layers it holds (a KV cache): its tensors, as a Model's shard has them, and
// its bytes as a snapshot or a checkpoint carries them. Runner::step writes it (runner.cpp on the order).
#pragma once
#include <cstdint>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "model/hparams.h"
#include "model/shard.h"

namespace model {

struct Model;
struct KvCache;

// A KV cache's tensors of layer il on a node (hl: its share of the heads, ModelShard::shard_hparams) of n_cells cells, made in
// ctx (no data): KvCache::init makes them so, and model/costs/layer_costs.h counts a KV cache's bytes by them
struct LayerCache {
	ggml_tensor *conv = nullptr, *ssm = nullptr, *k = nullptr, *v = nullptr, *idx_raw = nullptr, *idx_pool = nullptr,
		    *ple_hist = nullptr;
	static constexpr int tensors_most = 7;	// tensors a layer's state has, at most
};
LayerCache layer_cache(ggml_context *ctx, const Hparams &hl, int il, int n_cells);
// a KV cache's cells for a context of n positions: llama.cpp pads the cells attention reads to 256
inline int kv_cache_cells(int n) { return (n + 255) / 256 * 256; }

// What keeps something made on a KV cache's tensors (a Runner's kept graphs, graph_cache.h): told when the
// state goes away, so that nothing kept outlives it.
struct KvCacheWatch {
	virtual void gone(KvCache &kv) = 0;

protected:
	~KvCacheWatch() = default;
};

// State of one sequence on this node's layers.
struct KvCache {
	ggml_context *ctx = nullptr;
	ggml_backend_buffer_t buf = nullptr;
	std::vector<ggml_tensor *> conv, ssm, k, v;	// per layer, null where it does not apply
	std::vector<ggml_tensor *> idx_raw, idx_pool;	// QSA layers: raw indexer keys per cell, pooled keys per
							// block (f16, as llama.cpp's indexer cache)
	ggml_tensor *ple_hist = nullptr;		// PLE conv history, if this node has the PLE layer
	std::vector<int32_t> tokens;			// tokens so far (PLE n-grams)
	int n_ctx = 0, n_past = 0;			// n_ctx: a multiple of 256
	ShardKey of;					// whose: the model's layers and its shard (init)
	int kpool = 0;					// cells per pooled block of the indexer's keys
	uint64_t id = 0;				// unique in the process: graphs kept for this KV cache's
							// tensors are found by it
	KvCacheWatch *watch = nullptr;			// the Runner keeping graphs of its tensors, if one is:
							// told as it goes away (in the destructor)

	KvCache() = default;
	KvCache(const KvCache &) = delete;
	KvCache &operator=(const KvCache &) = delete;
	~KvCache();
	// n_ctx rounded up to a multiple of 256. be null: its tensors with no data, in no_data_buffer() (weights.h), for a
	// Runner that sizes graphs (Model::describe); such a KV cache is not cleared, saved or loaded
	void init(const Model &m, ggml_backend_t be, int n_ctx);
	void clear();
	// All of it, to give a node of the same shard (a snapshot, a checkpoint) and to take on one initialised
	// for the same layers, shard and n_ctx. The bytes begin with eight int32: "ONST", n_past, the
	// tokens' count, first, last, P, rank, n_ctx; then the tokens, then every tensor as far as the
	// state has used it: of the tensors with a cell a row, the first n_past cells (kv_cache.cpp). A
	// node of 224 shards with an attention layer: 268 KiB and 1344 bytes a position used, not 2.95 MiB.
	void save(std::vector<char> &out) const;
	size_t saved_bytes(int n_past) const;	// ... how many they are of n_past positions, a token each (its data need not be there)
	bool fits(const char *data, size_t n) const;	// bytes save() made of a KV cache like this one
	void load(const char *data, size_t n);		// dies unless they fit
	static int32_t n_past_of(const char *data, size_t n);	// -1: not a KV cache's bytes
};

}	// namespace model
