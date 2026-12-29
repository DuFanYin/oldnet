#include "model/shard.h"

#include <format>
#include <optional>
#include <stdexcept>

namespace model {

std::pair<int64_t, int64_t> embd_share(const Hparams &hp, int P, int rank)
{
	const int64_t n = hp.n_embd / P;
	return { n * rank, n * (rank + 1) };
}

TensorRanges split_ranges(const Hparams &hp, const LayerTensor &row, int P, const Splits &sp, int r)
{
	TensorRanges c;
	if (P == 1 || (row.family == SplitFamily::mixes && !sp.mixes) || (row.family == SplitFamily::ple && !sp.ple))
		return c;
	const int64_t S = hp.ssm_state, Hk = hp.ssm_kheads, Hv = hp.ssm_vheads, nk = Hk / P, a = r * nk;
	auto key_heads = [&](int64_t base, int64_t unit) {  // [a, a + nk)
		c.segs.push_back({ base + unit * a, base + unit * (a + nk) });
	};
	auto value_heads = [&](int64_t base, int64_t unit) {  // those of the key heads [a, a + nk)
		for (int64_t j = 0; j < Hv / Hk; j++)
			key_heads(base + unit * j * Hk, unit);
	};
	const int64_t D = hp.head_dim, nq = hp.n_head / P, aq = r * nq;
	const int64_t ne = hp.n_expert / P, nf = hp.shexp_ff / P;
	const auto [lo, hi] = embd_share(hp, P, r);
	auto streams = [&] {  // the share in each stream
		for (int64_t st = 0; st < hp.hc; st++)
			c.segs.push_back({ st * hp.n_embd + lo, st * hp.n_embd + hi });
	};
	switch (row.split) {
	case TensorSplit::whole:
		break;
	case TensorSplit::deltanet_qkvz_rows:
	case TensorSplit::deltanet_qkv_rows:
		c.dim = 1;
		key_heads(0, S);
		key_heads(S * Hk, S);
		value_heads(2 * S * Hk, S);
		if (row.split == TensorSplit::deltanet_qkvz_rows)
			value_heads(2 * S * Hk + S * Hv, S);
		break;
	case TensorSplit::deltanet_beta_alpha_rows:
		c.dim = 1;
		value_heads(0, 1);
		value_heads(Hv, 1);
		break;
	case TensorSplit::deltanet_value_heads:
		c.dim = 0;
		value_heads(0, 1);
		break;
	case TensorSplit::deltanet_value_inputs:
		c.dim = 0;
		value_heads(0, S);
		break;
	case TensorSplit::query_rows:
		c = { 1, { { 2 * D * aq, 2 * D * (aq + nq) } } };
		break;
	case TensorSplit::kv_rows: {
		const int64_t g = aq / (hp.n_head / hp.n_head_kv);  // the KV head of the node's query heads
		c = { 1, { { D * g, D * (g + 1) } } };
		break;
	}
	case TensorSplit::query_inputs:
		c = { 0, { { D * aq, D * (aq + nq) } } };
		break;
	case TensorSplit::experts:
		c = { 2, { { ne * r, ne * (r + 1) } } };
		break;
	case TensorSplit::shared_rows:
		c = { 1, { { nf * r, nf * (r + 1) } } };
		break;
	case TensorSplit::shared_inputs:
		c = { 0, { { nf * r, nf * (r + 1) } } };
		break;
	case TensorSplit::embd_rows:
		c = { 1, { { lo, hi } } };
		break;
	case TensorSplit::embd_inputs:
		c = { 0, { { lo, hi } } };
		break;
	case TensorSplit::embd_rows_of_streams:
		c.dim = 1;
		streams();
		break;
	case TensorSplit::embd_inputs_of_streams:
		c.dim = 0;
		streams();
		break;
	}
	return c;
}

TensorRanges split_ranges(const Hparams &hp, const std::string &name, int P, const Splits &sp, int r)
{
	const std::optional<TensorRow> row = find_tensor(name);
	return row && row->scope == TensorScope::layer ? split_ranges(hp, *row->of_layer, P, sp, r) : TensorRanges{};
}

TensorRanges node_ranges(
	const Hparams &hp, const std::string &name, int P, const Splits &sp, int rank, int64_t head_lo, int64_t head_hi)
{
	return name == head_rows_name ? TensorRanges{ 1, { { head_lo, head_hi } } }
				      : split_ranges(hp, name, P, sp, rank);
}

ModelShard model_shard(const Hparams &hp, const ShardSpec &spec)
{
	ModelShard h;
	if (!spec.layers) {
		h.first = 0;
		h.last = -1;
	} else {
		h.first = spec.layers->first;
		h.last = spec.layers->last.value_or(hp.n_layer - 1);
		if (h.first < 0 || h.last >= hp.n_layer || h.first > h.last)
			throw std::runtime_error(
				std::format("layers {}-{} out of 0-{}", h.first, h.last, hp.n_layer - 1));
	}
	const bool has_last = h.has_layers() && h.last == hp.n_layer - 1;
	const RowSpan head = spec.head.value_or(RowSpan{ 0, has_last ? hp.n_vocab : 0 });
	h.head_lo = head.lo;
	h.head_hi = head.hi;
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
	// split layers (Hparams::can_split: share() throws unless the layers split so)
	if (rank < 0 || rank >= P || (P > 1 && !h.has_layers()))
		throw std::runtime_error(std::format(
			"split over {} nodes: rank {}, {}", P, rank, h.has_layers() ? "layers" : "no layers"));
	h.shard_hparams = hp.share(P);
	h.n_exp = hp.n_expert / P;
	h.e_lo = h.n_exp * rank;
	h.embd_lo = embd_share(hp, P, rank).first;
	return h;
}

// (A model with a tensor that the table has no row of is refused as its hyper-parameters are read.)
HeldTensors shard_tensors(const Hparams &hp, const ModelShard &h, const TensorIndex &index)
{
	HeldTensors held;
	for (const auto &[name, info] : index.tensors) {
		const std::optional<TensorRow> row = find_tensor(name);
		if (!row)
			continue;
		const bool is_held = row->scope == TensorScope::layer ? row->layer >= h.first && row->layer <= h.last
			: row->scope == TensorScope::head_rows        ? h.has_head
							       : row->scope == TensorScope::head_mix && h.has_head_mix;
		if (is_held)
			held[name] = { node_ranges(hp, name, h.P, h.splits, h.rank, h.head_lo, h.head_hi),
				row->is_repackable(), row->is_routed() };
	}
	return held;
}

ShardSpec shard_spec(const Stages &st, int P, int g, int k, int64_t n_vocab)
{
	const int G = st.G();
	if (g < 0 || g >= G || st.begin(g) >= st.end(g))
		throw std::runtime_error(std::format("stage {} of {}: no layers", g, G));
	const auto [lo, hi] = head_rows(G * P, g * P + k, n_vocab);
	return ShardSpec::of_layers(st.begin(g), st.end(g) - 1).with_head_rows(lo, hi).split_over(P, k, st.splits);
}

std::pair<int64_t, int64_t> head_rows(int S, int q, int64_t n_vocab)
{
	return { n_vocab * q / S, n_vocab * (q + 1) / S };
}

}  // namespace model
