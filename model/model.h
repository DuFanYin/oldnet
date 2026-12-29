// Qwen4-35B-A3B (llama.cpp arch qwen4exp) on ggml: the weights a node holds of it (shard.h: of a range of layers,
// or its share of them). hparams.h has its hyper-parameters, kv_cache.h the per-sequence state of those layers,
// graph.h builds the ops, runner.h runs a step.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "common/indexed_vector.h"
#include "ggml.h"
#include "model/gguf_model.h"
#include "model/hparams.h"
#include "model/shard.h"
#include "model/tables.h"
#include "model/tensor_table.h"
#include "model/weights.h"

namespace model {

// A step carries at most this many tokens: llama.cpp processes a prompt in ubatches of n_ubatch
// (512), and the engine must do the same to compute the same numbers.
constexpr int ubatch = 512;

struct Model {
	TensorIndex index;  // where its tensors are in the files it was opened on (none of one that was described)
	Hparams hp;
	Weights w;
	// the tables it reads rows of (tables.h): the token embeddings with layer 0, the PLE n-gram table with
	// the PLE layer; not weights it holds
	TableInfo tables[tab_n];
	ggml_tensor *out_norm = nullptr, *out_down = nullptr, *out_up = nullptr;  // the head's mix
	ggml_tensor *output = nullptr;                                            // its rows
	common::IndexedVector<LayerWeights> L;                                    // by layer

	// A load is two steps. First the files' facts: the hyper-parameters, where the tensors are, and what a node of
	// `spec` holds of them. The files' keys are freed when this returns: a process short of memory gives its heap
	// back to the system here, before the weights take their place.
	void open(const std::string &path, const ShardSpec &spec);
	// Then the weights. stop, if set, is asked before each read. False: it said to stop, and the Model is of no
	// use.
	[[nodiscard]] bool load_weights(const std::function<bool()> &stop = {});
	// Both, one after the other.
	[[nodiscard]] bool load(const std::string &path, const ShardSpec &spec, const std::function<bool()> &stop = {});
	// The shard (spec) of model src (opened) as load() would hold it, its weights with no data (Weights::describe):
	// a Runner on it builds graphs to size them, computing none (model/costs/graph_sizes.h). It keeps no index.
	void describe(const GgufModel &src, const ShardSpec &spec);
	uint64_t table_bytes() const { return tables[tab_embd].bytes() + tables[tab_ple].bytes(); }
	// What it holds: model_shard() of the ShardSpec that it was opened or described with.
	const ModelShard &shard() const { return shard_; }

private:
	ModelShard shard_;
	// the tables and the head's and layers' tensors, once the weights are there
	void wire(const TensorIndex &src);
};

}  // namespace model
