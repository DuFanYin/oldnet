#include "model/graph/subgraph.h"

#include "model/graph/graph.h"
#include "model/graph/inputs.h"

namespace model {

namespace {

// a layer of the node's layers attends without an indexer
bool unindexed(const ModelShard &h, const Hparams &hp)
{
	for (int il = h.first; il <= h.last; il++)
		if (!hp.is_recurrent(il) && !hp.is_qsa(il))
			return true;
	return false;
}

// a layer's mixer on x, its writes to the state in stores
ggml_tensor *mixer(GraphBuilder &bd, const SubgraphStep &s, const LayerWeights &l, int il, ggml_tensor *x)
{
	if (s.hp.is_recurrent(il))
		return bd.g.deltanet(l, s.st, il, x, bd.b.stores);
	ggml_tensor *p = bd.in(IN_POS, GGML_TYPE_I32, 4 * s.T);
	ggml_tensor *msk = s.masked ? bd.in(IN_MASK, GGML_TYPE_F16, s.n_kv, s.T) : nullptr;
	ggml_tensor *kvi = bd.in(IN_KV_IDX, GGML_TYPE_I64, s.T);
	return bd.g.attention(bd.b.gf, l, s.st, il, x, p, msk, kvi, s.n_kv,
			      s.hp.is_qsa(il) ? bd.qsa(s.n_past, s.n_kv) : s.no_qsa);
}

// the first layer's input: the tokens' embeddings, hc times
ggml_tensor *embed(GraphBuilder &bd, const SubgraphStep &s)
{
	const int E = s.E, HC = s.HC, T = s.T;
	ggml_tensor *e = bd.in(IN_EMBD, GGML_TYPE_F32, E, T);
	return bd.g.probe(ggml_repeat_4d(bd.b.ctx, ggml_reshape_3d(bd.b.ctx, e, E, 1, T), E, HC, T, 1), "hc_init");
}

// the PLE layer's n-gram rows of the step's tokens
ggml_tensor *ple_rows_in(GraphBuilder &bd, const SubgraphStep &s)
{
	return bd.in(IN_PLE, GGML_TYPE_F32, s.hp.ple_dim * s.hp.ple_heads, s.T);
}

ggml_tensor *ple(GraphBuilder &bd, const SubgraphStep &s, const LayerWeights &l, ggml_tensor *res)
{
	return bd.g.ple(l, s.st, ple_rows_in(bd, s), res, bd.b.stores);
}

// layer il's end: the FFN's combine of its residual streams and its FFN's output (the experts' sum), each kept
// for checking as llama.cpp names them
ggml_tensor *combined(GraphBuilder &bd, const SubgraphStep &s, int il)
{
	ggml_tensor *ffn = bd.g.probe(bd.in(IN_CUR, GGML_TYPE_F32, s.E, s.T), "ffn_out", il);
	return bd.g.probe(bd.g.hc_combine(bd.carried(C_RES), ffn, bd.carried(C_FINJ)), "l_last", il);
}

// layer il's residual streams as it opens: the token's embeddings or the stage's input on the stage's first
// layer, else the end of the layer before
ggml_tensor *opening(GraphBuilder &bd, const SubgraphStep &s, int il)
{
	if (il == s.plan.first)
		return s.m.shard.has_embd ? embed(bd, s) : bd.in(IN_HIDDEN, GGML_TYPE_F32, s.E, s.HC, s.T);
	return combined(bd, s, il - 1);
}

} // namespace

SubgraphStep::SubgraphStep(const Model &m_, const StagePlan &plan_, SequenceState &st_, int T_, bool head_, bool all_positions_)
	: m(m_), plan(plan_), st(st_), hp(m_.shard.shard_hparams), T(T_), n_past(st_.n_past), n_end(n_past + T),
	  n_kv(kv_cells(st_, n_end)), E(hp.n_embd), HC(hp.hc), head(head_), all_positions(all_positions_),
	  masked(unindexed(m_.shard, hp))
{
}

// A subgraph's graph (subgraph.h)
void build_subgraph(GraphBuilder &bd, const SubgraphStep &s, const Subgraph &p, int mx)
{
	ModelOps &g = bd.g;
	const LayerWeights &l = s.m.L[p.il];
	const int E = s.E, HC = s.HC, T = s.T;
	const int64_t NE = s.hp.n_expert, embd_lo = s.m.shard.embd_lo;	// this node's share of n_embd
	// floats a token of IN_CUR, the value of the all-reduce before it (a piece that calls it has one of its own, and
	// the subgraph before it one too)
	auto before = [&] { return s.plan.allreduces.at(p.ar_number - 1).value(s.plan.P); };
	switch (p.kind) {
	case SubgraphKind::PLE: {
		ggml_tensor *r = opening(bd, s, p.il);
		const ModelOps::PlePart pp = g.ple_part(l, ple_rows_in(bd, s), r, embd_lo);
		bd.out(pp.value);
		bd.out(pp.sums);
		bd.carry(C_RES, r);
		break;
	}
	case SubgraphKind::ATTN_MIX: {
		ggml_tensor *r;
		if (!p.opens) {		// the PLE layer's rest, of the sum: the value [n_embd, T], then the key's sums [2 hc, T]
			ggml_tensor *in = bd.in(IN_CUR, GGML_TYPE_F32, before() * T);
			ggml_tensor *value = ggml_view_2d(bd.b.ctx, in, E, T, ggml_row_size(in->type, E), 0);
			ggml_tensor *sums = ggml_view_2d(bd.b.ctx, in, 2 * HC, T, ggml_row_size(in->type, 2 * HC),
							 ggml_row_size(in->type, (int64_t)E * T));
			r = g.ple_rest(l, s.st, value, g.ple_score(sums), bd.carried(C_RES), bd.b.stores);
		} else {
			r = opening(bd, s, p.il);
			if (p.ple_inline)
				r = ple(bd, s, l, r);
		}
		bd.out(g.hc_down(g.hc_norm(r, l.hc_attn_norm), l.hc_attn_down_inject, embd_lo));
		bd.carry(C_RES, r);
		break;
	}
	case SubgraphKind::ATTN_IN: {
		ModelOps::Mix mix = g.hc_up(g.hc_norm(bd.carried(C_RES), l.hc_attn_norm), bd.in(IN_CUR, GGML_TYPE_F32, before(), T),
				     l.hc_attn_up, true, true, -1, embd_lo);
		bd.out(mix.cur);
		bd.carry(C_INJ, mix.inject);
		break;
	}
	case SubgraphKind::MIXER:
		bd.out(mixer(bd, s, l, p.il, bd.in(IN_CUR, GGML_TYPE_F32, E, T)));
		break;
	case SubgraphKind::FFN_MIX: {
		ggml_tensor *rb = g.hc_combine(bd.carried(C_RES), bd.in(IN_CUR, GGML_TYPE_F32, E, T), bd.carried(C_INJ));
		bd.out(g.hc_down(g.hc_norm(rb, l.hc_ffn_norm, p.il), l.hc_ffn_down_inject, embd_lo));
		bd.carry(C_RES, rb);
		break;
	}
	case SubgraphKind::FFN_IN: {
		ModelOps::Mix fm = g.hc_up(g.hc_norm(bd.carried(C_RES), l.hc_ffn_norm), bd.in(IN_CUR, GGML_TYPE_F32, before(), T),
				    l.hc_ffn_up, true, true, p.il, embd_lo);
		bd.out(fm.cur);
		bd.out(ggml_mul_mat(bd.b.ctx, l.gate_inp, fm.cur));
		bd.carry(C_FINJ, fm.inject);
		break;
	}
	case SubgraphKind::ROUTER: {	// of the summed logits, after the FFN's input in the value
		ggml_tensor *in = bd.in(IN_CUR, GGML_TYPE_F32, (E + NE) * T);
		ModelOps::MoeRoute rt = g.route_logits(ggml_view_2d(bd.b.ctx, in, NE, T, ggml_row_size(in->type, NE),
							  ggml_row_size(in->type, (int64_t)E * T)), p.il);
		bd.out(rt.sel);
		bd.out(rt.wts);
		break;
	}
	case SubgraphKind::EXPERTS: {	// on the FFN's input, the value's first part
		ggml_tensor *o = nullptr, *x = bd.in(IN_CUR, GGML_TYPE_F32, E, T);
		if (mx > 0)
			o = g.experts(l, x, bd.in(IN_LID, GGML_TYPE_I32, mx, T), bd.in(IN_LW, GGML_TYPE_F32, 1, mx, T), p.il);
		if (l.up_sh)
			o = o ? ggml_add(bd.b.ctx, o, g.shared(l, x, p.il)) : g.shared(l, x, p.il);
		bd.out(o);
		break;
	}
	case SubgraphKind::LAST: {
		ggml_tensor *r = combined(bd, s, p.il);
		bd.out(r);
		if (s.head)
			bd.out(head_input_graph(g, s.m, r, s.all_positions));
		break;
	}
	}
}

}	// namespace model
