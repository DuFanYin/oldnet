// Qwen4-35B-A3B's hyper-parameters (llama.cpp arch qwen4exp), as its GGUF gives them, checked against what this
// engine implements.
#pragma once
#include <cstdint>
#include <vector>

#include "model/gguf_model.h"

namespace model {

struct Hparams {
	int n_layer, n_embd, hc, hc_lr, n_vocab;
	int n_head, n_head_kv, head_dim, n_rot, sections[4];
	float rope_base, eps, w_scale;
	int n_expert, n_used, shexp_ff;
	int ssm_state, ssm_kheads, ssm_vheads, ssm_inner, conv_k;
	std::vector<int64_t> recurrent, ple_layers;
	int ple_ngram, ple_per_gram, ple_heads, ple_dim, ple_conv_k, ple_eos;
	std::vector<int64_t> ple_mult, ple_off, ple_vocab;
	int qsa_budget;  // tokens a QSA layer attends to beyond its last incomplete block (indexer top_k)
	int idx_heads, idx_dim, kpool;  // QSA indexer: query heads, head size, cells per pooled block
	std::vector<int64_t> compress;  // per layer: QSA block size, 0 for no indexer

	static constexpr int max_ngram = 8;

	void load(const GgufModel &g);
	bool is_recurrent(int il) const { return recurrent[il] != 0; }
	bool is_qsa(int il) const { return !is_recurrent(il) && compress[il] > 0; }
	bool is_ple(int il) const;
	int qkv_dim() const { return 2 * ssm_state * ssm_kheads + ssm_state * ssm_vheads; }
	// can layers be split over P nodes: whole heads, experts and quantization blocks (Q8_0: 32)
	// on every node (of the shared expert's inner rows, of n_embd), a node's query heads within one KV head's
	// group
	bool splits(int P) const;
	// one of P nodes' share of the heads, when layers are split over P (ModelShard::shard_hparams); dies unless
	// splits(P)
	Hparams share(int P) const;
};

}  // namespace model
