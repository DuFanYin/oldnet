#include "model/tensor_table.h"

#include <charconv>
#include <format>

#include "model/tables.h"

namespace model {

namespace {

constexpr LayerTensor row(const char *suffix, TensorLayers layers, ggml_tensor *LayerWeights::*field,
	TensorSplit split = TensorSplit::whole, SplitFamily family = SplitFamily::always)
{
	return { suffix, layers, field, split, family };
}

using enum TensorLayers;

constexpr LayerTensor rows[] = {
	// the hyper-connections' two mixes, the mixer's and the FFN's: a norm, a projection down with the inject, one
	// up
	row("hc_attn_norm.weight", all, &LayerWeights::hc_attn_norm),
	row("hc_attn_down_inject.weight", all, &LayerWeights::hc_attn_down_inject, TensorSplit::embd_inputs_of_streams,
		SplitFamily::mixes),
	row("hc_attn_up.weight", all, &LayerWeights::hc_attn_up, TensorSplit::embd_rows_of_streams, SplitFamily::mixes),
	row("hc_ffn_norm.weight", all, &LayerWeights::hc_ffn_norm),
	row("hc_ffn_down_inject.weight", all, &LayerWeights::hc_ffn_down_inject, TensorSplit::embd_inputs_of_streams,
		SplitFamily::mixes),
	row("hc_ffn_up.weight", all, &LayerWeights::hc_ffn_up, TensorSplit::embd_rows_of_streams, SplitFamily::mixes),
	// Gated DeltaNet
	row("attn_qkv_gate.weight", deltanet, &LayerWeights::qkvz, TensorSplit::deltanet_qkvz_rows),
	row("ssm_beta_alpha.weight", deltanet, &LayerWeights::ba, TensorSplit::deltanet_beta_alpha_rows),
	row("ssm_a", deltanet, &LayerWeights::ssm_a, TensorSplit::deltanet_value_heads).never_repacked(),
	row("ssm_dt.bias", deltanet, &LayerWeights::ssm_dt, TensorSplit::deltanet_value_heads).never_repacked(),
	row("ssm_conv1d.weight", deltanet, &LayerWeights::conv1d, TensorSplit::deltanet_qkv_rows).never_repacked(),
	row("ssm_norm.weight", deltanet, &LayerWeights::ssm_norm),
	row("ssm_out.weight", deltanet, &LayerWeights::ssm_out, TensorSplit::deltanet_value_inputs),
	// attention
	row("attn_q.weight", attention, &LayerWeights::wq, TensorSplit::query_rows),
	row("attn_k.weight", attention, &LayerWeights::wk, TensorSplit::kv_rows),
	row("attn_v.weight", attention, &LayerWeights::wv, TensorSplit::kv_rows),
	row("attn_output.weight", attention, &LayerWeights::wo, TensorSplit::query_inputs),
	row("attn_q_norm.weight", attention, &LayerWeights::q_norm),
	row("attn_k_norm.weight", attention, &LayerWeights::k_norm),
	// ... and its indexer
	row("indexer.q_proj.weight", indexed, &LayerWeights::idx_q),
	row("indexer.k_proj.weight", indexed, &LayerWeights::idx_k),
	row("indexer.q_norm.weight", indexed, &LayerWeights::idx_q_norm),
	row("indexer.k_norm.weight", indexed, &LayerWeights::idx_k_norm),
	// the router and the routed experts
	row("ffn_gate_inp.weight", all, &LayerWeights::gate_inp, TensorSplit::embd_inputs, SplitFamily::mixes),
	row("ffn_up_exps.weight", all, &LayerWeights::up_exps, TensorSplit::experts).routed(),
	row("ffn_gate_exps.weight", all, &LayerWeights::gate_exps, TensorSplit::experts).routed(),
	row("ffn_down_exps.weight", all, &LayerWeights::down_exps, TensorSplit::experts).routed(),
	// the shared expert
	row("ffn_up_shexp.weight", all, &LayerWeights::up_sh, TensorSplit::shared_rows).absent_in_some(),
	row("ffn_gate_shexp.weight", all, &LayerWeights::gate_sh, TensorSplit::shared_rows).absent_in_some(),
	row("ffn_down_shexp.weight", all, &LayerWeights::down_sh, TensorSplit::shared_inputs).absent_in_some(),
	row("ffn_gate_inp_shexp.weight", all, &LayerWeights::gate_inp_sh).absent_in_some(),
	// the PLE layer
	row("ple_key.weight", ple, &LayerWeights::ple_key, TensorSplit::embd_rows_of_streams, SplitFamily::ple),
	row("ple_value.weight", ple, &LayerWeights::ple_value, TensorSplit::embd_rows, SplitFamily::ple),
	row("ple_norm_key.weight", ple, &LayerWeights::ple_norm_key),
	row("ple_norm_query.weight", ple, &LayerWeights::ple_norm_query),
	row("ple_norm_conv.weight", ple, &LayerWeights::ple_norm_conv),
	row("ple_conv1d.weight", ple, &LayerWeights::ple_conv1d).never_repacked(),
};

}  // namespace

std::span<const LayerTensor> layer_tensors() { return rows; }

std::optional<TensorRow> find_tensor(std::string_view name)
{
	if (name == head_rows_name)
		return TensorRow{ TensorScope::head_rows };
	if (name == head_mix_norm_name || name == head_mix_down_name || name == head_mix_up_name)
		return TensorRow{ TensorScope::head_mix };
	for (const char *table : table_names)
		if (name == table)
			return TensorRow{ TensorScope::table };
	constexpr std::string_view prefix = "blk.";
	if (!name.starts_with(prefix))
		return std::nullopt;
	int layer = -1;
	const char *const end = name.data() + name.size();
	const auto [after, error] = std::from_chars(name.data() + prefix.size(), end, layer);
	if (error != std::errc() || after == end || *after != '.' || layer < 0)
		return std::nullopt;
	const std::string_view suffix(after + 1, end);
	for (const LayerTensor &of_layer : rows)
		if (suffix == of_layer.suffix)
			return TensorRow{ TensorScope::layer, layer, &of_layer };
	return std::nullopt;
}

std::string layer_tensor_name(int layer, const LayerTensor &row) { return std::format("blk.{}.{}", layer, row.suffix); }

}  // namespace model
