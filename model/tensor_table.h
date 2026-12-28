// The model's tensors, a row each. Which part of a tensor a node holds, where a load may put it, which field of a
// layer's weights it is and how its bytes are counted all follow from its row, and from nothing else: a name is
// looked up here, once, and no other file tells tensors apart by their names.
#pragma once
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "ggml.h"

namespace model {

// A layer's tensors as the graphs take them. Null: the layer has none such.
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

// The layers that have a tensor (Hparams::has): every one, the Gated DeltaNets, the attention layers, those of them
// with an indexer (QSA), the PLE layer.
enum class TensorLayers { all, deltanet, attention, indexed, ple };

// How a layer's tensor is divided among the P nodes of a stage (split_ranges, shard.h, makes the ranges). A node holds
// its share of the heads, of the experts, of the shared expert's inner dimension, or of n_embd.
enum class TensorSplit {
	whole,  // every node holds all of it
	// Gated DeltaNet, by key heads, with the value heads that use them (value head h uses key head h mod Hk):
	deltanet_qkvz_rows,        // rows: S a head of q and of k, S a value head of v and of z
	deltanet_qkv_rows,         // rows: the same without z
	deltanet_beta_alpha_rows,  // rows: one a value head of beta, then of alpha
	deltanet_value_heads,      // elements: one a value head
	deltanet_value_inputs,     // inputs: S a value head
	// attention, by query heads, with the one KV head that a node's query heads share:
	query_rows,    // rows: q and its gate, D each, a query head
	kv_rows,       // rows: the D of the KV head
	query_inputs,  // inputs: D a query head
	experts,       // the matrices of a stack
	// the shared expert, by its inner dimension:
	shared_rows,
	shared_inputs,
	// by the share of n_embd (embd_share):
	embd_rows,
	embd_inputs,
	embd_rows_of_streams,    // the share in each of the hc residual streams
	embd_inputs_of_streams,  // ...
};

// When a tensor is divided as its row says: always, or only where its family is split (Splits, shard.h), every node
// holding it whole otherwise.
enum class SplitFamily { always, mixes, ple };

struct LayerTensor {
	const char *suffix;  // its name is blk.<layer>.<suffix>
	TensorLayers layers;
	ggml_tensor *LayerWeights::*field;
	TensorSplit split = TensorSplit::whole;
	SplitFamily family = SplitFamily::always;
	// ggml is asked whether its CPU repacks it (CPU_REPACK, as llama.cpp loads the matrices of matrix products).
	// Never a convolution's kernel, which the graph reshapes, nor what is no matrix's weight.
	bool is_repackable = true;
	// A stack of matrices of which mul_mat_id takes those that the router chose: a token reads n_used of its
	// n_expert.
	bool is_routed = false;
	bool may_be_absent = false;  // a model may have none (the shared expert)

	constexpr LayerTensor never_repacked() const
	{
		LayerTensor row = *this;
		row.is_repackable = false;
		return row;
	}
	constexpr LayerTensor routed() const
	{
		LayerTensor row = *this;
		row.is_routed = true;
		return row;
	}
	constexpr LayerTensor absent_in_some() const
	{
		LayerTensor row = *this;
		row.may_be_absent = true;
		return row;
	}
};

// Every tensor that a layer may have.
std::span<const LayerTensor> layer_tensors();

// The output head: a row a token id, of which a node holds a range. And the head's mix, which makes the head's input,
// on the node with the last layer.
inline constexpr const char *head_rows_name = "output.weight";
inline constexpr const char *head_mix_norm_name = "output_hc_norm.weight",
			    *head_mix_down_name = "output_hc_down.weight", *head_mix_up_name = "output_hc_up.weight";

// What a name is: a layer's tensor, the head's mix, the head's rows, or a table that a step reads rows of (tables.h),
// which no node loads.
enum class TensorScope { layer, head_mix, head_rows, table };
struct TensorRow {
	TensorScope scope;
	int layer = -1;                         // of a layer's tensor
	const LayerTensor *of_layer = nullptr;  // its row
	bool is_repackable() const { return scope == TensorScope::layer ? of_layer->is_repackable : true; }
	bool is_routed() const { return scope == TensorScope::layer && of_layer->is_routed; }
};
// Nothing: the model has no tensor of this name.
std::optional<TensorRow> find_tensor(std::string_view name);
// The name of a layer's tensor.
std::string layer_tensor_name(int layer, const LayerTensor &row);

}  // namespace model
