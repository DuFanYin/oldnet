// Where a load puts a tensor: in the node's own memory as the file has it, or repacked by ggml's CPU backend
// (CPU_REPACK, as llama.cpp loads the matrices that its CPU repacks). ggml is asked, the way llama.cpp asks it.
#pragma once
#include <cstdint>
#include <string>

#include "ggml-backend.h"
#include "ggml.h"
#include "model/shard.h"
#include "model/tensor_part.h"

namespace model {

enum class Place { own_memory, repacked };

// A tensor as Weights::load places it, none of it read: its buffer type's name (CPU_REPACK or CPU) and its shape there
struct PlacedTensor {
	std::string name, buft;
	ggml_type type = GGML_TYPE_F32;
	int n_dims = 0;
	int64_t ne[4] = { 1, 1, 1, 1 };
};

// ggml's CPU device, and its buffer type that repacks if it has one.
class Placing {
public:
	Placing();
	// Of a held tensor's part, of that type. n_used: the experts a token, for the question about a stack of them.
	Place place_of(ggml_type type, const TensorPart &part, const HeldTensor &held, int n_used) const;
	// Null for Place::repacked on a CPU that repacks nothing.
	ggml_backend_buffer_type_t buffer_type(Place place) const;

private:
	ggml_backend_dev_t device_;
	ggml_backend_buffer_type_t repack_;  // null: this CPU repacks nothing
};

}  // namespace model
