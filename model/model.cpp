#include "model/model.h"

#include <malloc.h>

#include <format>
#include <stdexcept>

namespace model {

bool Model::load(const std::string &path, const ShardSpec &spec, bool private_mem, std::function<bool()> stop)
{
	g.open(path);
	if (g.arch != "qwen4exp")
		throw std::runtime_error(std::format("{}: architecture {}, expected qwen4exp", path, g.arch));
	hp.load(g);
	shard = model_shard(hp, spec);
	WeightSpec weight_spec = shard_weight_spec(hp, shard, private_mem);
	weight_spec.stop = std::move(stop);
	g.drop_metadata();  // all read (hp): it does not stay in memory with the weights (a node of 200 MiB: 22 MiB of
			    // it)
	malloc_trim(0);     // and goes back to the system before the weights take their place (5 MiB of the heap)
	if (!w.load(g, weight_spec))
		return false;
	wire(g);
	return true;
}

void Model::describe(const GgufModel &src, const ShardSpec &spec)
{
	if (src.arch != "qwen4exp")
		throw std::runtime_error(std::format("architecture {}, expected qwen4exp", src.arch));
	hp.load(src);
	shard = model_shard(hp, spec);
	w.describe(src, shard_weight_spec(hp, shard, true));
	wire(src);
}

void Model::wire(const GgufModel &src)
{
	bool ple = false;
	for (int64_t l : hp.ple_layers)
		ple = ple || (l >= shard.first && l <= shard.last);
	tables[tab_embd] = table_info(src, tab_embd, shard.has_embd);
	tables[tab_ple] = table_info(src, tab_ple, ple);
	if (shard.has_head_mix) {
		out_norm = w.get("output_hc_norm.weight");
		out_down = w.get("output_hc_down.weight");
		out_up = w.get("output_hc_up.weight");
	}
	if (shard.has_head)
		output = w.get("output.weight");
	L.assign(hp.n_layer, LayerWeights{});
	for (int il = shard.first; il <= shard.last; il++) {
		auto t = [&](const char *n) { return w.find(std::format("blk.{}.{}", il, n)); };
		auto r = [&](const char *n) { return w.get(std::format("blk.{}.{}", il, n)); };
		LayerWeights &l = L[il];
		l.hc_attn_norm = r("hc_attn_norm.weight");
		l.hc_attn_down_inject = r("hc_attn_down_inject.weight");
		l.hc_attn_up = r("hc_attn_up.weight");
		l.hc_ffn_norm = r("hc_ffn_norm.weight");
		l.hc_ffn_down_inject = r("hc_ffn_down_inject.weight");
		l.hc_ffn_up = r("hc_ffn_up.weight");
		if (hp.is_recurrent(il)) {
			l.qkvz = r("attn_qkv_gate.weight");
			l.ba = r("ssm_beta_alpha.weight");
			l.ssm_a = r("ssm_a");
			l.ssm_dt = r("ssm_dt.bias");
			l.conv1d = r("ssm_conv1d.weight");
			l.ssm_norm = r("ssm_norm.weight");
			l.ssm_out = r("ssm_out.weight");
		} else {
			l.wq = r("attn_q.weight");
			l.wk = r("attn_k.weight");
			l.wv = r("attn_v.weight");
			l.wo = r("attn_output.weight");
			if (hp.is_qsa(il)) {
				l.idx_q = r("indexer.q_proj.weight");
				l.idx_k = r("indexer.k_proj.weight");
				l.idx_q_norm = r("indexer.q_norm.weight");
				l.idx_k_norm = r("indexer.k_norm.weight");
			}
			l.q_norm = r("attn_q_norm.weight");
			l.k_norm = r("attn_k_norm.weight");
		}
		l.gate_inp = r("ffn_gate_inp.weight");
		l.up_exps = r("ffn_up_exps.weight");
		l.gate_exps = r("ffn_gate_exps.weight");
		l.down_exps = r("ffn_down_exps.weight");
		l.up_sh = t("ffn_up_shexp.weight");
		l.gate_sh = t("ffn_gate_shexp.weight");
		l.down_sh = t("ffn_down_shexp.weight");
		l.gate_inp_sh = t("ffn_gate_inp_shexp.weight");
		if (hp.is_ple(il)) {
			l.ple_key = r("ple_key.weight");
			l.ple_value = r("ple_value.weight");
			l.ple_norm_key = r("ple_norm_key.weight");
			l.ple_norm_query = r("ple_norm_query.weight");
			l.ple_norm_conv = r("ple_norm_conv.weight");
			l.ple_conv1d = r("ple_conv1d.weight");
		}
	}
}

}  // namespace model
