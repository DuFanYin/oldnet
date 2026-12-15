// Weights a node needs, as ggml tensors.
//
// Every tensor goes to one of three places:
//   repacked  the matrices ggml's CPU backend can repack (CPU_REPACK: an interleaved layout with
//             faster kernels, as llama.cpp loads them): the routed experts
//   mapped    in mmap mode, everything else that is one contiguous range of its file (fast to start,
//             for single-process development)
//   private   in node mode everything else, read into the node's own memory, so that it counts
//             against the node's cgroup like a real machine's RAM (read with O_DIRECT, past the
//             page cache, as a real node reads its own storage); in mmap mode the parts of
//             tensors that are not one contiguous range (a split layer's part, see TensorRanges)
// The tables a step reads a few rows of are not weights (tables.h).
#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "model/gguf_model.h"

namespace model {

// A part of a tensor: segments [lo, hi) along one dimension, laid one after another (rows of a
// matrix, a range of its input elements, a range of stacked experts). Along dimension 0 the
// segments must start and end on whole quantization blocks.
struct TensorRanges {
	int dim = -1;		// -1: the whole tensor
	std::vector<std::pair<int64_t, int64_t>> segs;
};

struct WeightSpec {
	std::function<bool(const std::string &)> want;		// tensors this node needs
	std::function<bool(const std::string &)> repackable;	// may go to CPU_REPACK if supported
	std::function<bool(const std::string &)> is_id;		// used by mul_mat_id (stacked experts)
	std::function<TensorRanges(const std::string &)> ranges;		// the part of a tensor to load; unset: all
	int n_used = 8;						// experts per token, for the support probe
	bool private_mem = false;				// node mode: read the rest into private memory
	std::function<bool()> stop;	// if set, asked before each read: true, the load stops there
};

// A tensor as Weights::load places it, none of it read: its buffer type's name (CPU_REPACK, CPU, or
// CPU_Mapped for one in a file mapping) and its shape there
struct PlacedTensor {
	std::string name, buft;
	ggml_type type = GGML_TYPE_F32;
	int n_dims = 0;
	int64_t ne[4] = { 1, 1, 1, 1 };
};

// A private or repacked tensor's bytes are read and set through a window of at most this many bytes (load()).
constexpr size_t LOAD_WINDOW = 4u << 20;

// The bytes a node's buffer takes for the part c of tensor `name` (aligned as ggml places a tensor in a CPU
// buffer): what Weights::load allocates for it, private or repacked
uint64_t held_bytes(const std::string &name, const TensorInfo &ti, const TensorRanges &c);

// can CPU_REPACK take the part c of a tensor: all of it, or a range of stacked experts (repacking interleaves
// rows in groups: ranges of rows stay in the plain layout)
bool may_repack(const std::string &name, const TensorInfo &ti, const TensorRanges &c);

// What Weights::load reads a tensor's part through: its read buffer (whole aligned blocks of the file) and the
// buffer it gathers a part's segments in. A load makes each once, as large as the largest of its tensors needs, and
// holds them until it returns: besides the weights, that is what a load takes.
struct LoadBuffers {
	uint64_t read = 0, gather = 0;
	void most(const LoadBuffers &o)
	{
		read = std::max(read, o.read);
		gather = std::max(gather, o.gather);
	}
	uint64_t bytes() const { return read + gather; }
};
// repacked: whether it goes to CPU_REPACK (true takes at least as much as false: what a plan counts, whatever
// the CPU repacks); mapped: its bytes come from a mapping of the file (no read buffer, but a part's segments are
// still gathered). A node reads its shard privately (mapped false): what a plan counts.
LoadBuffers load_buffers(const std::string &name, const TensorInfo &ti, const TensorRanges &c, bool repacked,
			 bool mapped = false);

// A buffer of no bytes that tensors with no data say they are in: ggml's graph allocator takes such a tensor as
// allocated elsewhere, as it takes a weight or a state's tensor, so that a graph built on them (Weights::describe,
// SequenceState::describe) is sized as the same graph on real ones is (model/cost/graph_sizes.h). Nothing reads or writes
// through it. One for the process, never freed.
ggml_backend_buffer_t no_data_buffer();

struct Weights {
	std::map<std::string, ggml_tensor *> index;
	size_t bytes = 0, repacked = 0, mapped = 0, priv = 0;

	Weights() = default;
	Weights(const Weights &) = delete;
	Weights &operator=(const Weights &) = delete;
	~Weights();		// the buffers freed, the files unmapped (a node loading another shard)
	// false if spec.stop said to stop: what was read is of no use (freed with these Weights)
	bool load(const GgufModel &m, const WeightSpec &spec);
	// load()'s tensors as it places them (their types and shapes there), with no data: in no_data_buffer(), none of
	// them read (graphs built on them are sized, not computed: model/cost/graph_sizes.h)
	void describe(const GgufModel &m, const WeightSpec &spec);
	LoadBuffers buffers;	// what the last load read through (none for tensors it maps)
	static std::vector<PlacedTensor> placed(const GgufModel &m, const WeightSpec &spec);	// load()'s placing alone
	ggml_tensor *find(const std::string &name) const;
	ggml_tensor *get(const std::string &name) const;	// dies if absent

private:
	std::vector<void *> maps;				// per file, null if not mapped
	std::vector<size_t> map_sizes;
	std::vector<ggml_backend_buffer_t> map_bufs;
	ggml_context *ctx_map = nullptr, *ctx_priv = nullptr, *ctx_repack = nullptr, *ctx_none = nullptr;
	ggml_backend_buffer_t buf_priv = nullptr, buf_repack = nullptr;
};

}	// namespace model
