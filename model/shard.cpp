#include "model/shard.h"

#include <cstdio>
#include <format>
#include <stdexcept>

namespace model {

std::pair<int64_t, int64_t> embd_share(const Hparams &hp, int P, int rank)
{
	const int64_t n = hp.n_embd / P;
	return { n * rank, n * (rank + 1) };
}

// The rank-th of P nodes' share of a layer tensor: Gated
// DeltaNet by key heads (with the value heads that use them: value head h uses key head h mod Hk),
// QSA by query heads (with the one KV head they share), routed experts by id, the shared expert by
// its inner dimension; where sp splits them, the mixes and the router, and the PLE layer's products, by the node's
// share of n_embd (embd_share): each mix's projection down's inputs of that share in each of the hc streams and its
// up's rows of it, the router's inputs of it, the PLE value's rows of it and the PLE key's rows of it in each stream.
// The rest (those families unsplit, the shared expert's gate, norms, indexer, the PLE layer's convolution) every
// node holds whole.
TensorRanges split_ranges(const Hparams &hp, const std::string &name, int P, const Splits &sp, int r)
{
	TensorRanges c;
	const size_t dot = name.find('.', 4);
	if (P == 1 || name.rfind("blk.", 0) != 0 || dot == std::string::npos)
		return c;
	const std::string n = name.substr(dot + 1);
	const int64_t S = hp.ssm_state, Hk = hp.ssm_kheads, Hv = hp.ssm_vheads, nk = Hk / P, a = r * nk;
	auto heads = [&](int64_t base, int64_t unit,
			     bool values) {  // key heads [a, a + nk), or the value heads of them
		for (int64_t j = 0; j < (values ? Hv / Hk : 1); j++)
			c.segs.push_back({ base + unit * (a + j * Hk), base + unit * (a + nk + j * Hk) });
	};
	const int64_t D = hp.head_dim, nq = hp.n_head / P, aq = r * nq, g = aq / (hp.n_head / hp.n_head_kv);
	const int64_t ne = hp.n_expert / P, nf = hp.shexp_ff / P;
	if (n == "attn_qkv_gate.weight" || n == "ssm_conv1d.weight") {  // rows: q, k, v (and z) per head
		c.dim = 1;
		heads(0, S, false);
		heads(S * Hk, S, false);
		heads(2 * S * Hk, S, true);
		if (n == "attn_qkv_gate.weight")
			heads(2 * S * Hk + S * Hv, S, true);
	} else if (n == "ssm_beta_alpha.weight") {  // rows: beta, alpha per value head
		c.dim = 1;
		heads(0, 1, true);
		heads(Hv, 1, true);
	} else if (n == "ssm_a" || n == "ssm_dt.bias") {
		c.dim = 0;
		heads(0, 1, true);
	} else if (n == "ssm_out.weight") {  // inputs: S per value head
		c.dim = 0;
		heads(0, S, true);
	} else if (n == "attn_q.weight")  // rows: q and gate of every query head
		c = { 1, { { 2 * D * aq, 2 * D * (aq + nq) } } };
	else if (n == "attn_k.weight" || n == "attn_v.weight")
		c = { 1, { { D * g, D * (g + 1) } } };
	else if (n == "attn_output.weight")
		c = { 0, { { D * aq, D * (aq + nq) } } };
	else if (n == "ffn_up_exps.weight" || n == "ffn_gate_exps.weight" || n == "ffn_down_exps.weight")
		c = { 2, { { ne * r, ne * (r + 1) } } };
	else if (n == "ffn_up_shexp.weight" || n == "ffn_gate_shexp.weight")
		c = { 1, { { nf * r, nf * (r + 1) } } };
	else if (n == "ffn_down_shexp.weight")
		c = { 0, { { nf * r, nf * (r + 1) } } };
	else if (sp.mixes &&
		(n == "hc_attn_down_inject.weight" || n == "hc_attn_up.weight" || n == "hc_ffn_down_inject.weight" ||
			n == "hc_ffn_up.weight")) {
		const auto [lo, hi] = embd_share(hp, P, r);  // an up's rows, a down's inputs: the share in each stream
		c.dim = n == "hc_attn_up.weight" || n == "hc_ffn_up.weight" ? 1 : 0;
		for (int64_t st = 0; st < hp.hc; st++)
			c.segs.push_back({ st * hp.n_embd + lo, st * hp.n_embd + hi });
	} else if (sp.mixes && n == "ffn_gate_inp.weight") {  // inputs: the share
		const auto [lo, hi] = embd_share(hp, P, r);
		c = { 0, { { lo, hi } } };
	} else if (sp.ple && n == "ple_value.weight") {  // rows: the share
		const auto [lo, hi] = embd_share(hp, P, r);
		c = { 1, { { lo, hi } } };
	} else if (sp.ple && n == "ple_key.weight") {  // rows: the share in each stream
		const auto [lo, hi] = embd_share(hp, P, r);
		c.dim = 1;
		for (int64_t st = 0; st < hp.hc; st++)
			c.segs.push_back({ st * hp.n_embd + lo, st * hp.n_embd + hi });
	}
	return c;
}

bool weight_repackable(const std::string &n)
{
	return n.find("conv1d") == std::string::npos && n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0;
}

TensorRanges node_ranges(
	const Hparams &hp, const std::string &name, int P, const Splits &sp, int rank, int64_t head_lo, int64_t head_hi)
{
	return name == "output.weight" ? TensorRanges{ 1, { { head_lo, head_hi } } }
				       : split_ranges(hp, name, P, sp, rank);  // a row a token id
}

ModelShard model_shard(const Hparams &hp, const ShardSpec &spec)
{
	ModelShard h;
	if (spec.first < 0) {
		h.first = 0;
		h.last = -1;
	} else {
		h.first = spec.first;
		h.last = spec.last < 0 ? hp.n_layer - 1 : spec.last;
		if (h.last >= hp.n_layer || h.first > h.last)
			throw std::runtime_error(
				std::format("layers {}-{} out of 0-{}", h.first, h.last, hp.n_layer - 1));
	}
	const bool has_last = h.has_layers() && h.last == hp.n_layer - 1;
	h.head_lo = spec.head_lo;
	h.head_hi = spec.head_hi < 0 ? (has_last ? hp.n_vocab : h.head_lo) : spec.head_hi;
	if (h.head_lo < 0 || h.head_hi > hp.n_vocab || h.head_lo > h.head_hi)
		throw std::runtime_error(std::format("head rows {}-{} out of 0-{}", h.head_lo, h.head_hi, hp.n_vocab));
	h.has_embd = h.has_layers() && h.first == 0;
	h.has_head = h.head_lo < h.head_hi;
	h.has_head_mix = has_last;
	h.P = spec.P;
	h.rank = spec.rank;
	h.splits = spec.P > 1 ? spec.splits : Splits{};
	const int P = h.P, rank = h.rank;
	if (!h.has_layers() && !h.has_head)
		throw std::runtime_error("a node needs layers or rows of the head");
	// split layers (Hparams::splits: share() dies unless the layers split so)
	if (rank < 0 || rank >= P || (P > 1 && !h.has_layers()))
		throw std::runtime_error(std::format(
			"split over {} nodes: rank {}, {}", P, rank, h.has_layers() ? "layers" : "no layers"));
	h.shard_hparams = hp.share(P);
	h.n_exp = hp.n_expert / P;
	h.e_lo = h.n_exp * rank;
	h.embd_lo = embd_share(hp, P, rank).first;
	return h;
}

WeightSpec shard_weight_spec(const Hparams &hp, const ModelShard &h, bool private_mem)
{
	WeightSpec spec;
	spec.want = [h](const std::string &name) {
		int il;
		if (sscanf(name.c_str(), "blk.%d.", &il) == 1)
			return il >= h.first && il <= h.last;
		if (name == "output.weight")
			return h.has_head;
		if (name.rfind("output", 0) == 0)  // the head's mix
			return h.has_head_mix;
		return false;
	};
	spec.ranges = [hp, h](const std::string &n) {
		return node_ranges(hp, n, h.P, h.splits, h.rank, h.head_lo, h.head_hi);
	};
	spec.repackable = weight_repackable;
	spec.is_id = [](const std::string &n) { return n.find("_exps.") != std::string::npos; };
	spec.n_used = hp.n_used;
	spec.private_mem = private_mem;
	return spec;
}

ShardSpec shard_spec(const Stages &st, int P, int g, int k, int64_t n_vocab)
{
	const int G = st.G();
	if (g < 0 || g >= G || st.begin(g) >= st.end(g))
		throw std::runtime_error(std::format("stage {} of {}: no layers", g, G));
	ShardSpec spec;
	spec.first = st.begin(g);
	spec.last = st.end(g) - 1;
	spec.P = P;
	spec.rank = k;
	spec.splits = st.splits;
	std::tie(spec.head_lo, spec.head_hi) = head_rows(G * P, g * P + k, n_vocab);
	return spec;
}

std::pair<int64_t, int64_t> head_rows(int S, int q, int64_t n_vocab)
{
	return { n_vocab * q / S, n_vocab * (q + 1) / S };
}

}  // namespace model
