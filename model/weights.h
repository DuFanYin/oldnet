// Weights a node needs, as ggml tensors, in the node's own memory.
//
// Every tensor goes to one of two places (placing.h):
//   repacked  the matrices that ggml's CPU backend repacks (CPU_REPACK, as llama.cpp loads them)
//   private   everything else, as the file has it
// A node holds a part of a tensor (tensor_part.h) where its layers are split. The tables a step reads a few rows of are
// not weights (tables.h).
#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "model/gguf_model.h"
#include "model/placing.h"
#include "model/shard.h"

namespace model {

// A tensor's bytes are read and set through a window of at most this many bytes (load()).
constexpr size_t load_window = 4u << 20;

// The bytes of what Weights::load reads through: its read buffer (whole aligned blocks of the file) and the buffer it
// gathers a part's segments in. A load makes each once, as large as its largest tensor needs: besides the weights, that
// is what it takes.
struct LoadBuffers {
	uint64_t read = 0, gather = 0;
	void update_max(const LoadBuffers &o)
	{
		read = std::max(read, o.read);
		gather = std::max(gather, o.gather);
	}
	uint64_t bytes() const { return read + gather; }
};
// repacked: whether it goes to CPU_REPACK (true takes at least as much as false: what a plan counts, whatever
// the CPU repacks).
LoadBuffers load_buffers(const std::string &name, const TensorInfo &ti, const TensorRanges &c, bool repacked);

// A buffer of no bytes that tensors with no data say they are in: ggml's graph allocator takes such a tensor as
// allocated elsewhere, as it takes a weight or a KV cache's tensor, so that a graph built on them (Weights::describe,
// KvCache::init with no backend) is sized as the same graph on real ones is (model/costs/graph_sizes.h). Nothing reads
// or writes through it. One for the process, never freed.
ggml_backend_buffer_t no_data_buffer();

struct Weights {
	std::map<std::string, ggml_tensor *> index;
	// The bytes loaded: in all, repacked, and as the file has them.
	size_t bytes = 0, repacked = 0, as_in_file = 0;
	LoadBuffers buffers;  // what the last load read through

	Weights() = default;
	Weights(const Weights &) = delete;
	Weights &operator=(const Weights &) = delete;
	// The held tensors, from the model's files. n_used: the experts a token (placing.h).
	void load(const TensorIndex &file, const HeldTensors &held, int n_used);
	// ... stop, if set, is asked before each read. False: it said to stop, and what was read is of no use.
	[[nodiscard]] bool load(
		const TensorIndex &file, const HeldTensors &held, int n_used, const std::function<bool()> &stop);
	// load()'s tensors as it places them (their types and shapes there), with no data: in no_data_buffer(), none of
	// them read (graphs built on them are sized, not computed: model/costs/graph_sizes.h)
	void describe(const TensorIndex &file, const HeldTensors &held, int n_used);
	// load()'s placing alone
	static std::vector<PlacedTensor> placed(const TensorIndex &file, const HeldTensors &held, int n_used);
	ggml_tensor *find(const std::string &name) const;
	ggml_tensor *get(const std::string &name) const;  // throws if absent

private:
	ggml_context_ptr ctx_priv_, ctx_repack_, ctx_none_;
	ggml_backend_buffer_ptr buf_priv_, buf_repack_;  // freed before the contexts
};

}  // namespace model
