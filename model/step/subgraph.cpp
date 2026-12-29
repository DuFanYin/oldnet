#include "model/step/subgraph.h"

#include "model/step/graph.h"
#include "model/step/inputs.h"

namespace model {

namespace {

// a layer of the plan's attends without an indexer
bool unindexed(const StagePlan &plan, const UnsplitHparams &hp)
{
	for (int il = plan.first; il <= plan.last; il++)
		if (!hp.is_recurrent(il) && !hp.is_qsa(il))
			return true;
	return false;
}

// a layer's mixer on x, its writes to the KV cache in stores
ggml_tensor *mixer(GraphBuilder &bd, const SubgraphStep &s, const LayerWeights &l, int il, ggml_tensor *x)
{
	if (s.hp.is_recurrent(il))
		return bd.g.deltanet(l, s.kv, il, x, bd.b.stores);
	ggml_tensor *p = bd.in(in_pos, GGML_TYPE_I32, int64_t{ 4 } * s.T);
	ggml_tensor *msk = s.masked ? bd.in(in_mask, GGML_TYPE_F16, s.n_kv, s.T) : nullptr;
	ggml_tensor *kvi = bd.in(in_kv_idx, GGML_TYPE_I64, s.T);
	return bd.g.attention(
		bd.b.gf, l, s.kv, il, x, p, msk, kvi, s.n_kv, s.hp.is_qsa(il) ? bd.qsa(s.n_past, s.n_kv) : s.no_qsa);
}

// the first layer's input: the tokens' embeddings, hc times
ggml_tensor *embed(GraphBuilder &bd, const SubgraphStep &s)
{
	const int E = s.E, HC = s.HC, T = s.T;
	ggml_tensor *e = bd.in(in_embd, GGML_TYPE_F32, E, T);
	return bd.g.watch(ggml_repeat_4d(bd.b.ctx, ggml_reshape_3d(bd.b.ctx, e, E, 1, T), E, HC, T, 1), "hc_init");
}

// the PLE layer's n-gram rows of the step's tokens
ggml_tensor *ple_rows_in(GraphBuilder &bd, const SubgraphStep &s)
{
	return bd.in(in_ple, GGML_TYPE_F32, int64_t{ s.hp.ple_dim } * s.hp.ple_heads, s.T);
}

ggml_tensor *ple(GraphBuilder &bd, const SubgraphStep &s, const LayerWeights &l, ggml_tensor *res)
{
	return bd.g.ple(l, s.kv, ple_rows_in(bd, s), res, bd.b.stores);
}

// layer il's end: the FFN's combine of its residual streams res and inject finj and its FFN's output (the experts'
// sum, the value of the all-reduce before), each kept for checking as llama.cpp names them
ggml_tensor *combined(GraphBuilder &bd, const SubgraphStep &s, int il, ggml_tensor *res, ggml_tensor *finj)
{
	ggml_tensor *ffn = bd.g.watch(bd.in(in_cur, GGML_TYPE_F32, s.E, s.T), "ffn_out", il);
	return bd.g.watch(bd.g.hc_combine(res, ffn, finj), "l_last", il);
}

// layer il's residual streams as it opens: the token's embeddings or the stage's input on the stage's first layer,
// else the end of the layer before. The stage before's last layer ends here when it hands off its last all-reduce
// (StagePlan::incoming_handoff): its residual streams and inject came as the input, its experts' sum as the value of
// the all-reduce the step waits at first.
ggml_tensor *opening(GraphBuilder &bd, const SubgraphStep &s, int il)
{
	if (il != s.plan.first)
		return combined(bd, s, il - 1, bd.carried(c_res), bd.carried(c_finj));
	if (s.plan.reads_embeddings())
		return embed(bd, s);
	if (!s.plan.incoming_handoff)
		return bd.in(in_hidden, GGML_TYPE_F32, s.E, s.HC, s.T);
	ggml_context *ctx = bd.b.ctx;
	const StageOutputFormat format = stage_output_format(s.hp, s.plan.P);
	ggml_tensor *in = bd.in(in_hidden, GGML_TYPE_F32, format.floats() * s.T);
	ggml_tensor *res = ggml_view_3d(
		ctx, in, s.E, s.HC, s.T, ggml_row_size(in->type, s.E), ggml_row_size(in->type, format.streams), 0);
	ggml_tensor *finj =
		ggml_view_2d(ctx, in, s.HC, s.T, ggml_row_size(in->type, s.HC), float_bytes(format.inject_begin(s.T)));
	return combined(bd, s, il - 1, ggml_cont(ctx, res), ggml_cont(ctx, finj));
}

}  // namespace

SubgraphStep::SubgraphStep(
	const Model &m_, const StagePlan &plan_, KvCache &kv_, int T_, bool head_, bool all_positions_)
	: m(m_),
	  plan(plan_),
	  kv(kv_),
	  hp(m_.shard().shard_hparams),
	  T(T_),
	  n_past(kv_.n_past),
	  n_end(n_past + T),
	  n_kv(kv_cells(kv_, n_end)),
	  E(hp.n_embd),
	  HC(hp.hc),
	  head(head_),
	  all_positions(all_positions_),
	  masked(unindexed(plan_, hp))
{
}

void build_subgraph(GraphBuilder &bd, const SubgraphStep &s, const Subgraph &p, int mx)
{
	ModelOps &g = bd.g;
	const LayerWeights &l = s.m.L[p.il];
	const int E = s.E, HC = s.HC, T = s.T;
	const int64_t n_expert = s.hp.n_expert, embd_lo = s.m.shard().embd_lo;  // this node's share of n_embd
	const int64_t mix_lo = s.plan.splits.mixes ? embd_lo : 0;  // ... of the mixes', whole if they are not split
	// the mix's projection down made before the subgraph (Subgraph::projected), the nodes' sum if the mixes are
	// split
	auto projected = [&] { return bd.in(in_cur, GGML_TYPE_F32, s.hp.hc_lr + HC, T); };
	// the layer's residual streams its attention takes: as it opens (the PLE layer whole on them, if it is inline),
	// or the PLE layer's rest on them, of its all-reduce's sum: the value [n_embd, T], then the key's sums [2 hc,
	// T]
	auto streams = [&] {
		if (p.opens) {
			ggml_tensor *r = opening(bd, s, p.il);
			return p.ple_inline ? ple(bd, s, l, r) : r;
		}
		const SumFormat format{ s.plan.allreduces.at(p.allreduce_number - 1), s.plan.P, T };
		const int64_t shares = format.shares_per_token(), added = format.per_token.added;  // n_embd, 2 hc
		ggml_tensor *in = bd.in(in_cur, GGML_TYPE_F32, format.value_floats());
		ggml_tensor *value = ggml_view_2d(bd.b.ctx, in, shares, T, ggml_row_size(in->type, shares), 0);
		ggml_tensor *sums = ggml_view_2d(
			bd.b.ctx, in, added, T, ggml_row_size(in->type, added), float_bytes(format.added_begin()));
		return g.ple_rest(l, s.kv, value, g.ple_score(sums), bd.carried(c_res), bd.b.stores);
	};
	switch (p.kind) {
	case SubgraphKind::ple: {
		ggml_tensor *r = opening(bd, s, p.il);
		const ModelOps::PlePart pp = g.ple_part(l, ple_rows_in(bd, s), r, embd_lo);
		bd.out(pp.value);
		bd.out(pp.sums);
		bd.carry(c_res, r);
		break;
	}
	case SubgraphKind::attn_mix: {
		ggml_tensor *r = streams();
		bd.out(g.hc_down(g.hc_norm(r, l.hc_attn_norm), l.hc_attn_down_inject, mix_lo));
		bd.carry(c_res, r);
		break;
	}
	case SubgraphKind::attn_in: {
		ModelOps::Mix mix;
		if (p.projected)  // of this node's share
			mix = g.hc_up(g.hc_norm(bd.carried(c_res), l.hc_attn_norm), projected(), l.hc_attn_up, true,
				true, -1, mix_lo);
		else {
			ggml_tensor *r = streams();
			mix = g.hc_mix(r, l.hc_attn_norm, l.hc_attn_down_inject, l.hc_attn_up, true, true);
			bd.carry(c_res, r);
		}
		bd.out(mix.cur);
		bd.carry(c_inj, mix.inject);
		break;
	}
	case SubgraphKind::mixer:
		bd.out(mixer(bd, s, l, p.il, bd.in(in_cur, GGML_TYPE_F32, E, T)));
		break;
	case SubgraphKind::ffn_mix: {
		ggml_tensor *rb =
			g.hc_combine(bd.carried(c_res), bd.in(in_cur, GGML_TYPE_F32, E, T), bd.carried(c_inj));
		ggml_tensor *li = g.hc_down(g.hc_norm(rb, l.hc_ffn_norm, p.il), l.hc_ffn_down_inject, mix_lo);
		bd.out(li);
		bd.carry(c_res, rb);
		if (p.gives_stage_output) {
			// the inject is the part of li that hc_up would take
			bd.out(rb);
			bd.out(ggml_view_2d(bd.b.ctx, li, HC, T, li->nb[1], ggml_row_size(li->type, s.hp.hc_lr)));
		}
		break;
	}
	case SubgraphKind::ffn_in: {
		ModelOps::Mix fm;
		ggml_tensor *rb;    // the layer's residual streams the FFN's combine takes
		if (p.projected) {  // as the attention's
			rb = bd.carried(c_res);
			fm = g.hc_up(g.hc_norm(rb, l.hc_ffn_norm), projected(), l.hc_ffn_up, true, true, p.il, mix_lo);
		} else {
			rb = g.hc_combine(bd.carried(c_res), bd.in(in_cur, GGML_TYPE_F32, E, T), bd.carried(c_inj));
			fm = g.hc_mix(rb, l.hc_ffn_norm, l.hc_ffn_down_inject, l.hc_ffn_up, true, true, p.il);
			bd.carry(c_res, rb);
		}
		bd.out(fm.cur);
		bd.out(ggml_mul_mat(bd.b.ctx, l.gate_inp, fm.cur));
		bd.carry(c_finj, fm.inject);
		if (p.gives_stage_output) {
			// copies: a carried value is not a tensor of this graph
			bd.out(ggml_cont(bd.b.ctx, rb));
			bd.out(ggml_cont(bd.b.ctx, fm.inject));
		}
		break;
	}
	case SubgraphKind::router: {  // of the summed logits, after the FFN's input in the value
		// the value of the FFN's input's all-reduce; with the mixes whole, what the node's own ffn_in gave, as
		// a value of one node
		const SumFormat format = s.plan.splits.mixes
			? SumFormat{ s.plan.allreduces.at(p.allreduce_number - 1), s.plan.P, T }
			: SumFormat{ { E, n_expert }, 1, T };
		ggml_tensor *in = bd.in(in_cur, GGML_TYPE_F32, format.value_floats());
		ModelOps::MoeRoute rt =
			g.route_logits(ggml_view_2d(bd.b.ctx, in, n_expert, T, ggml_row_size(in->type, n_expert),
					       float_bytes(format.added_begin())),
				p.il);
		bd.out(rt.sel);
		bd.out(rt.wts);
		break;
	}
	case SubgraphKind::experts: {  // on the FFN's input, the value's first part
		ggml_tensor *o = nullptr, *x = bd.in(in_cur, GGML_TYPE_F32, E, T);
		if (mx > 0)
			o = g.experts(
				l, x, bd.in(in_lid, GGML_TYPE_I32, mx, T), bd.in(in_lw, GGML_TYPE_F32, 1, mx, T), p.il);
		if (l.up_sh)
			o = o ? ggml_add(bd.b.ctx, o, g.shared(l, x, p.il)) : g.shared(l, x, p.il);
		bd.out(o);
		break;
	}
	case SubgraphKind::last: {
		ggml_tensor *r = combined(bd, s, p.il, bd.carried(c_res), bd.carried(c_finj));
		bd.out(r);
		if (s.head)
			bd.out(head_input_graph(g, s.m, r, s.all_positions));
		break;
	}
	}
}

}  // namespace model
