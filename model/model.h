// Qwen4-35B-A3B (llama.cpp arch qwen4exp) on ggml: the weights a node holds of it (shard.h: of a range of layers,
// or its share of them). hparams.h has its hyper-parameters, kv_cache.h the per-sequence state of those layers,
// graph.h builds the ops, runner.h runs a step.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "ggml.h"
#include "model/gguf_model.h"
#include "model/hparams.h"
#include "model/shard.h"
#include "model/tables.h"
#include "model/weights.h"

namespace model {

// A step carries at most this many tokens: llama.cpp processes a prompt in ubatches of n_ubatch
// (512), and the engine must do the same to compute the same numbers.
constexpr int ubatch = 512;

struct LayerWeights {
	ggml_tensor *hc_attn_norm, *hc_attn_down_inject, *hc_attn_up;
	ggml_tensor *hc_ffn_norm, *hc_ffn_down_inject, *hc_ffn_up;
	ggml_tensor *qkvz, *ba, *ssm_a, *ssm_dt, *conv1d, *ssm_norm, *ssm_out;  // Gated DeltaNet
	ggml_tensor *wq, *wk, *wv, *wo, *q_norm, *k_norm;                       // QSA
	ggml_tensor *idx_q, *idx_k, *idx_q_norm, *idx_k_norm;                   // QSA indexer
	ggml_tensor *gate_inp, *up_exps, *gate_exps, *down_exps;                // routed experts
	ggml_tensor *up_sh, *gate_sh, *down_sh, *gate_inp_sh;                   // shared expert
	ggml_tensor *ple_key, *ple_value, *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv1d;
};

struct Model {
	GgufModel g;
	Hparams hp;
	ModelShard shard;  // what it holds (model_shard(), of the ShardSpec it was loaded or described with)
	Weights w;
	// the tables it reads rows of (tables.h): the token embeddings with layer 0, the PLE n-gram table with
	// the PLE layer; not weights it holds
	TableInfo tables[tab_n];
	ggml_tensor *out_norm = nullptr, *out_down = nullptr, *out_up = nullptr;  // the head's mix
	ggml_tensor *output = nullptr;                                            // its rows
	std::vector<LayerWeights> L;

	// A node holds layers, rows of the head, or both.
	// private_mem: node mode (weights in the process's own memory), else everything mapped. stop, if set, is
	// asked before each read of the weights: true, the load stops there and returns false (what was
	// read is of no use: the Model is to go)
	bool load(const std::string &path, const ShardSpec &spec, bool private_mem, std::function<bool()> stop = {});
	// The shard (spec) of model src (opened) as load() would hold it, its weights with no data (Weights::describe):
	// a Runner on it builds graphs to size them, computing none (model/costs/graph_sizes.h). Its g stays unopened.
	void describe(const GgufModel &src, const ShardSpec &spec);
	uint64_t table_bytes() const { return tables[tab_embd].bytes() + tables[tab_ple].bytes(); }

private:
	void wire(const GgufModel &src);  // the tables and the head's and layers' tensors, once the weights are there
};

}  // namespace model
