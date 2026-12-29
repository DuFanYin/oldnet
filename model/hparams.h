// Qwen4-35B-A3B's hyper-parameters (llama.cpp arch qwen4exp), as its GGUF gives them, checked against what this
// engine implements. The model's are Hparams; a node's, with its share of the heads of split layers, are ShardHparams;
// what a split leaves alone is their common part, UnsplitHparams.
#pragma once
#include <cstdint>
#include <vector>

#include "common/indexed_vector.h"
#include "model/gguf_model.h"
#include "model/tensor_table.h"

namespace model {

// What is the same for the model and for every node's share of it.
struct UnsplitHparams {
	int n_layer, n_embd, hc, hc_lr, n_vocab;
	int head_dim, n_rot, sections[4];
	float rope_base, eps, w_scale;
	int n_expert, n_used, shexp_ff;  // all the experts: the router sees them all (a node's: ModelShard::n_exp)
	int ssm_state, ssm_inner, conv_k;
	common::IndexedVector<int64_t> recurrent;  // per layer: whether it is a Gated DeltaNet
	std::vector<int64_t> ple_layers;           // which layers have the PLE
	int ple_ngram, ple_per_gram, ple_heads, ple_dim, ple_conv_k, ple_eos;
	common::IndexedVector<uint64_t> ple_mult, ple_off, ple_vocab;  // a multiplier a token of an n-gram; a head each
	int qsa_budget;  // tokens a QSA layer attends to beyond its last incomplete block (indexer top_k)
	int idx_heads, idx_dim, kpool;            // QSA indexer: query heads, head size, cells per pooled block
	common::IndexedVector<int64_t> compress;  // per layer: QSA block size, 0 for no indexer

	static constexpr int max_ngram = 8;

	bool is_recurrent(int il) const { return recurrent[il] != 0; }
	bool is_qsa(int il) const { return !is_recurrent(il) && compress[il] > 0; }
	bool is_ple(int il) const;
	// whether layer il has the tensors that those layers have
	bool has(int il, TensorLayers layers) const;
};

// The heads of the layers' mixers: attention's query heads and KV heads, Gated DeltaNet's key heads and value heads.
// A split divides them among the nodes of a layer.
struct HeadCounts {
	int n_head, n_head_kv;
	int ssm_kheads, ssm_vheads;
};

// A node's: its share of the heads, when layers are split over P nodes (ModelShard::shard_hparams); the model's
// own counts with one node a layer. Made by Hparams::share.
struct ShardHparams : UnsplitHparams, HeadCounts {
	int qkv_dim() const { return 2 * ssm_state * ssm_kheads + ssm_state * ssm_vheads; }
};

// The model's.
struct Hparams : UnsplitHparams, HeadCounts {
	void load(const GgufModel &g);
	// can layers be split over P nodes: whole heads, experts and quantization blocks (Q8_0: 32)
	// on every node (of the shared expert's inner rows, of n_embd), a node's query heads within one KV head's
	// group
	bool can_split(int P) const;
	// one of P nodes' share of the heads; throws unless can_split(P)
	ShardHparams share(int P) const;
};

}  // namespace model
