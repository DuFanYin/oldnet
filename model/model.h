// Qwen4-35B-A3B (llama.cpp arch qwen4exp) on ggml: hyper-parameters, the weights of a range of
// layers (or a node's share of them) and the per-sequence state of those layers. graph.h builds
// the ops, runner.h runs a step; docs/compute.md says how.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "model/gguf_model.h"
#include "model/tables.h"
#include "model/weights.h"

// A step carries at most this many tokens: llama.cpp processes a prompt in pieces of n_ubatch
// (512), and the engine must do the same to compute the same numbers.
constexpr int UBATCH = 512;

struct Hparams {
	int n_layer, n_embd, hc, hc_lr, n_vocab;
	int n_head, n_head_kv, head_dim, n_rot, sections[4];
	float rope_base, eps, w_scale;
	int n_expert, n_used, shexp_ff;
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
	// can layers be split over P nodes: whole heads, experts and slices of quantization blocks (Q8_0: 32)
	// on every node (of the shared expert's inner rows, of n_embd), a node's query heads within one KV head's
	// group
	bool splits(int P) const;
	// one of P nodes' share of the heads, when layers are split over P (Model::hl); dies unless splits(P)
	Hparams share(int P) const;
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
// output head (token ids); with the last layer, the head's mix, which makes the head's input (the last
// position's residual streams mixed and normed) that every node's rows take. The defaults are the whole
// model. With P > 1 every layer of the range is split over P nodes (docs/compute.md, Split layers) and
// this node is the rank-th of them: it holds its share of the heads, experts and shared expert, and all
// of the rest.
struct Slice {
	int first = 0, last = -1;		// layers; last -1: through the last layer; first -1: none
	int64_t head_lo = 0, head_hi = -1;	// output rows [lo, hi); hi -1: all of them if the node
						// has the last layer, else none
	int P = 1, rank = 0;			// split layers: nodes per layer, this node's place among them
};

// The layers of each of G stages: stage g holds [first[g], first[g + 1]). How they are divided is
// model/budget.h's (divide_layers: by a node's memory); the reference (tools/model_check) is one stage.
struct Stages {
	std::vector<int> first;		// G + 1: each stage's first layer, then the number of layers
	int G() const { return (int)first.size() - 1; }
	int begin(int g) const { return first[g]; }
	int end(int g) const { return first[g + 1]; }
	static Stages whole(int n_layer) { return Stages{ { 0, n_layer } }; }
};

// What shard (g, k) of stages of P shards holds of a model of n_vocab rows of the head: stage g's
// layers, split over the stage's P shards, rank k the k-th, and its rows of the head, every shard's
// share: of the G P shards the (g P + k)-th (head_rows; the protocol's shard number, protocol/layout.h)
Slice shard_slice(const Stages &st, int P, int g, int k, int64_t n_vocab);
// shard q of S's rows of the head: [V q / S, V (q + 1) / S)
std::pair<int64_t, int64_t> head_rows(int S, int q, int64_t n_vocab);
// may weight `name` go to CPU_REPACK (Model::load's WeightSpec::repackable): the matrices of matrix
// products, not the conv kernels (reshaped in the graph)
bool weight_repackable(const std::string &name);

// The part of tensor `name` that rank `rank` of P nodes holds, the head's rows [head_lo, head_hi) of
// output.weight (Model::load's, and what model/budget.h counts)
Cut node_cut(const Hparams &hp, const std::string &name, int P, int rank, int64_t head_lo, int64_t head_hi);

// A split layer's all-reduce: the P partial sums added in rank order, the first, then each next one added to it.
// Every node adds them so and gets the same bits; the reference does the same.
inline void add_partials(float *out, const std::vector<const float *> &partials, size_t n)
{
	for (size_t i = 0; i < n; i++)
		out[i] = partials[0][i];
	for (size_t r = 1; r < partials.size(); r++)
		for (size_t i = 0; i < n; i++)
			out[i] += partials[r][i];
}

// An all-reduce's sum, the same on every node, of the partial sums in rank order, each its node's own bytes (its
// share, as it is) and then the `added` bytes that are added: their own bytes one after another, then what is added,
// added in rank order (add_partials, as the reference adds them); of the head's partial sums (each one or more bests
// of 8 bytes: a token of a shard's rows of the head and its logit), the best of them all: the highest logit, the lowest
// token of equals, whatever their order. Partial sums of fewer bytes, what is added not of floats or the head's not of
// bests of 8 bytes: none, and why says so.
std::vector<char> reduce_partials(const std::vector<std::vector<char>> &partials, size_t added, bool head, std::string &why);

struct Model {
	GgufModel g;
	Hparams hp;
	Hparams hl;			// hp with this node's share of the heads (= hp unless split): the
					// layer graphs and the state use it; the router sees all experts
	int P = 1, rank = 0;		// split layers (Slice)
	int64_t e_lo = 0, n_exp = 0;	// this node's routed experts: [e_lo, e_lo + n_exp)
	Weights w;
	int first = 0, last = -1;	// this node's layers (none if first > last)
	int64_t head_lo = 0, head_hi = 0;	// its rows of the output head (none if equal)
	bool has_embd = false;
	bool has_head = false;		// rows of the head
	bool has_head_mix = false;	// the head's mix (with the last layer): it makes the head's input
	// the tables it reads rows of (tables.h): the token embeddings with layer 0, the PLE n-gram table with
	// the PLE layer; not weights it holds
	TableInfo tables[TAB_N];
	ggml_tensor *out_norm = nullptr, *out_down = nullptr, *out_up = nullptr;	// the head's mix
	ggml_tensor *output = nullptr;							// its rows
	std::vector<LayerW> L;

	// A node holds layers, rows of the head, or both.
	// private_mem: node mode (weights in the process's own memory), else everything mapped. stop, if set, is
	// asked before each piece of the weights is read: true, the load stops there and returns false (what was
	// read is of no use: the Model is to go)
	bool load(const std::string &path, const Slice &slice, bool private_mem, std::function<bool()> stop = {});
	// The slice of model src (opened) as load() would hold it, its weights with no data (Weights::describe): a
	// Runner on it builds graphs to size them, computing none (model/graph_sizes.h). Its g stays unopened.
	void describe(const GgufModel &src, const Slice &slice);
	bool has_layers() const { return first <= last; }
	uint64_t table_bytes() const { return tables[TAB_EMBD].bytes() + tables[TAB_PLE].bytes(); }

private:
	void wire(const GgufModel &src);	// the tables and the head's and layers' tensors, once the weights are there
};

struct State;

// A state's tensors of layer il on a node (hl: its share of the heads, Model::hl) of n_cells cells, made in
// ctx (no data): State::init makes them so, and model/budget.h counts a state's bytes by them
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
	virtual void gone(State &st) = 0;

protected:
	~StateWatch() = default;
};

// State of one sequence on this node's layers: written by Runner::step (see runner.cpp on the order).
struct State {
	ggml_context *ctx = nullptr;
	ggml_backend_buffer_t buf = nullptr;
	std::vector<ggml_tensor *> conv, ssm, k, v;	// per layer, null where it does not apply
	std::vector<ggml_tensor *> idx_raw, idx_pool;	// QSA layers: raw indexer keys per cell, pooled keys per
							// block (f16, as llama.cpp's indexer cache)
	ggml_tensor *ple_hist = nullptr;		// PLE conv history, if this node has the PLE layer
	std::vector<int32_t> tokens;			// tokens so far (PLE n-grams)
	int n_ctx = 0, n_past = 0;			// n_ctx: a multiple of 256
	int first = 0, last = -1, P = 1, rank = 0;	// whose: the model's layers and its shard (init)
	int kpool = 0;					// cells per pooled block of the indexer's keys
	uint64_t id = 0;				// unique in the process: graphs kept for this state's
							// tensors are found by it
	StateWatch *watch = nullptr;			// the Runner keeping graphs of its tensors, if one is:
							// told as it goes away (in the destructor)

	State() = default;
	State(const State &) = delete;
	State &operator=(const State &) = delete;
	~State();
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

// The rank-th of P nodes' share of a layer tensor when layers are split (whole: dim -1).
Cut split_cut(const Hparams &hp, const std::string &name, int P, int rank);
// The rank-th of P nodes' share of the residual stream's n_embd, [first, end): of the mixer's and the FFN's mixed
// inputs, the mixes' rows up and projections' inputs and the router's inputs it holds (split_cut) and computes
// (runner.cpp)
std::pair<int64_t, int64_t> embd_share(const Hparams &hp, int P, int rank);

// The weights a node of slice holds and how, as Model::load reads them (Weights::placed: where each goes)
WeightSpec shard_spec(const Hparams &hp, const Slice &slice, bool private_mem);
