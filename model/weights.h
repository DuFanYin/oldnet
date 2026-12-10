// Weights a node needs, as ggml tensors.
//
// Every tensor goes to one of three places:
//   repacked  the matrices ggml's CPU backend can repack (CPU_REPACK: an interleaved layout with
//             faster kernels, as llama.cpp loads them): the routed experts
//   mapped    lazy tensors read from disk on demand (the PLE n-gram table, the token embeddings), and in mmap mode
//             everything else too (fast to start, for single-process development)
//   private   in node mode everything else, read into the node's own memory, so that it counts
//             against the node's cgroup like a real machine's RAM (read with O_DIRECT, past the
//             page cache, as a real node reads its own storage); in mmap mode the parts of
//             tensors that are not one contiguous range (a split layer's share, see Cut)
#pragma once
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "model/gguf_model.h"

// A part of a tensor: segments [lo, hi) along one dimension, laid one after another (rows of a
// matrix, a range of its input elements, a range of stacked experts). Along dimension 0 the
// segments must start and end on whole quantization blocks.
struct Cut {
	int dim = -1;		// -1: the whole tensor
	std::vector<std::pair<int64_t, int64_t>> segs;
};

struct WeightSpec {
	std::function<bool(const std::string &)> want;		// tensors this node needs
	std::function<bool(const std::string &)> lazy;		// stay mapped, read on demand
	std::function<bool(const std::string &)> repackable;	// may go to CPU_REPACK if supported
	std::function<bool(const std::string &)> is_id;		// used by mul_mat_id (stacked experts)
	std::function<Cut(const std::string &)> cut;		// the part of a tensor to load; unset: all
	int n_used = 8;						// experts per token, for the support probe
	bool private_mem = false;				// node mode: read the rest into private memory
};

struct Weights {
	std::map<std::string, ggml_tensor *> index;
	size_t bytes = 0, repacked = 0, mapped = 0, priv = 0;
	size_t lazy = 0;	// of bytes, the lazy tensors': not read at load, but held in storage to be read on demand

	Weights() = default;
	Weights(const Weights &) = delete;
	Weights &operator=(const Weights &) = delete;
	~Weights();		// the buffers freed, the shards unmapped (a node loading another share)
	void load(const GgufModel &m, const WeightSpec &spec);
	ggml_tensor *find(const std::string &name) const;
	ggml_tensor *get(const std::string &name) const;	// dies if absent

private:
	std::vector<void *> maps;				// per shard, null if not mapped
	std::vector<size_t> map_sizes;
	std::vector<ggml_backend_buffer_t> map_bufs;
	ggml_context *ctx_map = nullptr, *ctx_priv = nullptr, *ctx_repack = nullptr;
	ggml_backend_buffer_t buf_priv = nullptr, buf_repack = nullptr;
};
