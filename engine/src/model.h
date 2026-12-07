// Qwen4-35B-A3B (llama.cpp arch qwen4exp) on ggml: hyper-parameters, the weights of a range of
// layers, the per-sequence state of those layers, and one forward step over them.
// The graph follows llama.cpp src/models/qwen4exp.cpp at dd3417b; the design notes has notes.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf_model.h"
#include "weights.h"

// A step carries at most this many tokens: llama.cpp processes a prompt in pieces of n_ubatch
// (512), and the engine must do the same to compute the same numbers.
constexpr int UBATCH = 512;

struct Hparams {
	int n_layer, n_embd, hc, hc_lr, n_vocab;
	int n_head, n_head_kv, head_dim, n_rot, sections[4];
	float rope_base, eps, w_scale;
	int n_expert, n_used;
	int ssm_state, ssm_kheads, ssm_vheads, ssm_inner, conv_k;
	std::vector<int64_t> recurrent, ple_layers;
	int ple_ngram, ple_per_gram, ple_heads, ple_dim, ple_conv_k, ple_eos;
	std::vector<int64_t> ple_mult, ple_off, ple_vocab;
	int qsa_budget;		// tokens a QSA layer attends to beyond its last incomplete block (indexer top_k)
	int idx_heads, idx_dim, kpool;	// QSA indexer: query heads, head size, cells per pooled block
	std::vector<int64_t> compress;	// per layer: QSA block size, 0 for no indexer

	static constexpr int MAX_NGRAM = 8;

	void load(const GgufModel &g);
	bool is_recurrent(int il) const { return recurrent[il] != 0; }
	bool is_qsa(int il) const { return !is_recurrent(il) && compress[il] > 0; }
	bool is_ple(int il) const;
	int qkv_dim() const { return 2 * ssm_state * ssm_kheads + ssm_state * ssm_vheads; }
};

struct LayerW {
	ggml_tensor *hc_attn_norm, *hc_attn_down_inject, *hc_attn_up;
	ggml_tensor *hc_ffn_norm, *hc_ffn_down_inject, *hc_ffn_up;
	ggml_tensor *qkvz, *ba, *ssm_a, *ssm_dt, *conv1d, *ssm_norm, *ssm_out;		// Gated DeltaNet
	ggml_tensor *wq, *wk, *wv, *wo, *q_norm, *k_norm;				// QSA
	ggml_tensor *idx_q, *idx_k, *idx_q_norm, *idx_k_norm;				// QSA indexer
	ggml_tensor *gate_inp, *up_exps, *gate_exps, *down_exps;			// routed experts
	ggml_tensor *up_sh, *gate_sh, *down_sh, *gate_inp_sh;				// shared expert
	ggml_tensor *ple_key, *ple_value, *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv1d;
};

// What a node holds: a range of layers (layer 0 brings the embeddings) and a range of rows of the
// output head (token ids). The defaults are the whole model.
struct Part {
	int first = 0, last = -1;		// layers; last -1: through the last layer; first -1: none
	int64_t head_lo = 0, head_hi = -1;	// output rows [lo, hi); hi -1: all of them if the node
						// has the last layer, else none
};

struct Model {
	GgufModel g;
	Hparams hp;
	Weights w;
	int first = 0, last = -1;	// this node's layers (none if first > last)
	int64_t head_lo = 0, head_hi = 0;	// its rows of the output head (none if equal)
	bool has_embd = false, has_head = false;
	ggml_tensor *tok_embd = nullptr, *ple_table = nullptr;
	ggml_tensor *out_norm = nullptr, *out_down = nullptr, *out_up = nullptr, *output = nullptr;
	std::vector<LayerW> L;

	// A node holds layers, rows of the head, or both if it has the last layer and the whole head.
	// private_mem: node mode (weights in the process's own memory), else everything mapped
	void load(const std::string &path, const Part &part, bool private_mem);
	bool has_layers() const { return first <= last; }
};

// State of one sequence on this node's layers: written by step() (see model.cpp on the order).
struct State {
	ggml_context *ctx = nullptr;
	ggml_backend_buffer_t buf = nullptr;
	std::vector<ggml_tensor *> conv, ssm, k, v;	// per layer, null where it does not apply
	std::vector<ggml_tensor *> idx_raw, idx_pool;	// QSA layers: raw indexer keys per cell, pooled keys per
							// block (f16, as llama.cpp's indexer cache)
	ggml_tensor *ple_hist = nullptr;		// PLE conv history, if this node has the PLE layer
	std::vector<int32_t> tokens;			// tokens so far (PLE n-grams)
	int n_ctx = 0, n_past = 0;			// n_ctx: a multiple of 256

	void init(const Model &m, ggml_backend_t be, int n_ctx);	// n_ctx rounded up to a multiple of 256
	void clear();
};

// A named intermediate tensor of the last step, read back for checking (names as in llama.cpp).
struct Probe {
	std::string name;
	int64_t ne[4];
	std::vector<float> data;
};

// One step of T <= UBATCH tokens of one sequence through this node's layers.
struct StepIn {
	const int32_t *tokens = nullptr;	// the T token ids: needed with the embeddings or the PLE layer
	const float *hidden = nullptr;		// [n_embd, hc, T] from the node before; null on the first node
	int T = 0;
	bool all_logits = false;		// last node: logits of every position, else of the last one
	bool skip_head = false;			// a node with the head: no logits (a prompt piece before the last)
};

struct StepOut {
	std::vector<float> hidden;		// [n_embd, hc, T] for the next node, unless the head ran
	std::vector<float> logits;		// [head rows, 1 or T] if this node has the head
};

struct Runner {
	Model &m;
	ggml_backend_t be;
	ggml_gallocr_t ga;
	bool probes = false;		// keep the named intermediate tensors for checking
	std::vector<Probe> out_probes;
	uint64_t build_ns = 0, compute_ns = 0;	// last step: graph build, allocation and inputs; compute

	Runner(Model &m, ggml_backend_t be);
	~Runner();

	void step(State &st, const StepIn &in, StepOut &out);

	// A node with only rows of the head: their logits for the last of T positions of the hidden
	// state [n_embd, hc, T] (out.logits).
	void head(const float *hidden, int T, StepOut &out);
};

// Greedy sampling: the token with the largest logit (the first of equal ones, as llama.cpp).
int greedy(const float *logits, int n_vocab);
