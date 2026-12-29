// The part of a tensor that a node loads: its shape and bytes, and where they are among the tensor's bytes in the file.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

#include "ggml.h"
#include "model/gguf_model.h"
#include "model/shard.h"

namespace model {

// How ggml's CPU backend aligns a tensor's data in a buffer (its TENSOR_ALIGNMENT), CPU_REPACK's too.
constexpr size_t cpu_buffer_alignment = 32;

// One contiguous range of the file (offset, nbytes), or segments to be gathered from the whole tensor (gather()).
struct TensorPart {
	int64_t ne[4];
	int n_dims;
	size_t nbytes;
	bool whole = true, contiguous = true;
	size_t offset;  // if contiguous
	TensorRanges ranges;
	size_t outer = 1, stride = 0;  // gather: blocks of the dimensions above its dimension, their stride
};
// Throws unless the ranges are of the tensor: rising, inside it, on whole quantization blocks along dimension 0.
TensorPart part_of(const std::string &name, const TensorInfo &ti, const TensorRanges &ranges);

// The bytes of n indices along dim.
size_t span(const ggml_tensor *t, int dim, int64_t n);
// A part that is not contiguous, from the bytes of the blocks it is of (part.outer of them, part.stride apart).
void gather(const ggml_tensor *t, const TensorPart &part, const char *src, char *dst);

// The bytes a node's buffer takes for the part c of tensor `name` (aligned as ggml places a tensor in a CPU
// buffer): what Weights::load allocates for it, private or repacked
uint64_t tensor_buffer_bytes(const std::string &name, const TensorInfo &ti, const TensorRanges &c);

// can CPU_REPACK take the part: all of a tensor, or a range of stacked experts (repacking interleaves
// rows in groups: ranges of rows stay in the plain layout)
bool may_repack(const TensorPart &part);
bool may_repack(const std::string &name, const TensorInfo &ti, const TensorRanges &c);

}  // namespace model
