// Qwen4-35B-A3B (llama.cpp arch qwen4exp) on ggml: the weights a node holds of it (model_shard.h: of a range of layers,
// or its share of them) and the per-sequence state of those layers. hparams.h has its hyper-parameters, graph.h
// builds the ops, runner.h runs a step; docs/compute.md says how.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "model/gguf_model.h"
#include "model/hparams.h"
#include "model/model_shard.h"
#include "model/tables.h"
#include "model/weights.h"

namespace model {

// A step carries at most this many tokens: llama.cpp processes a prompt in ubatches of n_ubatch
// (512), and the engine must do the same to compute the same numbers.
constexpr int UBATCH = 512;


struct LayerWeights {
	ggml_tensor *hc_attn_norm, *hc_attn_down_inject, *hc_attn_up;
	ggml_tensor *hc_ffn_norm, *hc_ffn_down_inject, *hc_ffn_up;
	ggml_tensor *qkvz, *ba, *ssm_a, *ssm_dt, *conv1d, *ssm_norm, *ssm_out;		// Gated DeltaNet
	ggml_tensor *wq, *wk, *wv, *wo, *q_norm, *k_norm;				// QSA
	ggml_tensor *idx_q, *idx_k, *idx_q_norm, *idx_k_norm;				// QSA indexer
	ggml_tensor *gate_inp, *up_exps, *gate_exps, *down_exps;			// routed experts
	ggml_tensor *up_sh, *gate_sh, *down_sh, *gate_inp_sh;				// shared expert
	ggml_tensor *ple_key, *ple_value, *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv1d;
};

struct Model {
	GgufModel g;
	Hparams hp;
	ModelShard shard;			// what it holds (model_shard(), of the ShardSpec it was loaded or described with)
	Weights w;
	// the tables it reads rows of (tables.h): the token embeddings with layer 0, the PLE n-gram table with
	// the PLE layer; not weights it holds
	TableInfo tables[TAB_N];
	ggml_tensor *out_norm = nullptr, *out_down = nullptr, *out_up = nullptr;	// the head's mix
	ggml_tensor *output = nullptr;							// its rows
	std::vector<LayerWeights> L;

	// A node holds layers, rows of the head, or both.
	// private_mem: node mode (weights in the process's own memory), else everything mapped. stop, if set, is
	// asked before each read of the weights: true, the load stops there and returns false (what was
	// read is of no use: the Model is to go)
	bool load(const std::string &path, const ShardSpec &spec, bool private_mem, std::function<bool()> stop = {});
	// The shard (spec) of model src (opened) as load() would hold it, its weights with no data (Weights::describe): a
	// Runner on it builds graphs to size them, computing none (model/cost/graph_sizes.h). Its g stays unopened.
	void describe(const GgufModel &src, const ShardSpec &spec);
	uint64_t table_bytes() const { return tables[TAB_EMBD].bytes() + tables[TAB_PLE].bytes(); }

private:
	void wire(const GgufModel &src);	// the tables and the head's and layers' tensors, once the weights are there
};

struct SequenceState;

// A state's tensors of layer il on a node (hl: its share of the heads, ModelShard::shard_hparams) of n_cells cells, made in
// ctx (no data): SequenceState::init makes them so, and model/cost/budget.h counts a state's bytes by them
struct LayerState {
	ggml_tensor *conv = nullptr, *ssm = nullptr, *k = nullptr, *v = nullptr, *idx_raw = nullptr, *idx_pool = nullptr,
		    *ple_hist = nullptr;
	static constexpr int MOST = 7;	// tensors a layer's state has, at most
};
LayerState layer_state(ggml_context *ctx, const Hparams &hl, int il, int n_cells);
// a state's cells for a context of n positions: llama.cpp pads the cells attention reads to 256
inline int state_cells(int n) { return (n + 255) / 256 * 256; }

// What keeps something made on a state's tensors (a Runner's kept graphs, graph_cache.h): told when the
// state goes away, so that nothing kept outlives it.
struct StateWatch {
	virtual void gone(SequenceState &st) = 0;

protected:
	~StateWatch() = default;
};

// State of one sequence on this node's layers: written by Runner::step (see runner.cpp on the order).
struct SequenceState {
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
	uint64_t id = 0;				// unique in the process: graphs kept for this state's
							// tensors are found by it
	StateWatch *watch = nullptr;			// the Runner keeping graphs of its tensors, if one is:
							// told as it goes away (in the destructor)

	SequenceState() = default;
	SequenceState(const SequenceState &) = delete;
	SequenceState &operator=(const SequenceState &) = delete;
	~SequenceState();
	// n_ctx rounded up to a multiple of 256. be null: its tensors with no data, in no_data_buffer() (weights.h), for a
	// Runner that sizes graphs (Model::describe); such a state is not cleared, saved or loaded
	void init(const Model &m, ggml_backend_t be, int n_ctx);
	void clear();
	// All of it, to give a node of the same shard (a snapshot, a checkpoint) and to take on one initialised
	// for the same layers, shard and n_ctx. The bytes begin with eight int32: "ONST", n_past, the
	// tokens' count, first, last, P, rank, n_ctx; then the tokens, then every tensor as far as the
	// state has used it: of the tensors with a cell a row, the first n_past cells (model.cpp). A
	// node of 224 shards with an attention layer: 268 KiB and 1344 bytes a position used, not 2.95 MiB.
	void save(std::vector<char> &out) const;
	bool fits(const char *data, size_t n) const;	// bytes save() made of a state like this one
	void load(const char *data, size_t n);		// dies unless they fit
	static int32_t n_past_of(const char *data, size_t n);	// -1: not a state's bytes
};

}	// namespace model
