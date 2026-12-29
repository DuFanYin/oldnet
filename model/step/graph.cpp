#include "model/step/graph.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <vector>

#include "common/numbers.h"
#include "ggml-cpu.h"
#include "model/step/unfused_kernels.h"
#include "model/tensor_data.h"
#include "model/tensor_part.h"

namespace model {

// ggml's DSV4_HC_PRE (gated) on the CPU: the same arithmetic for each element in the same order, but row by row, which
// saves a 64-bit division and remainder per element.
// dst [n, T] = 1/hc * sum over the streams of x [n, hc, T] * sigmoid(gate [n, hc, T]); n: n_embd, or a share of it
// (x a view of those columns of every stream)
static void hc_pre_rows(ggml_tensor *dst, int ith, int nth, void *)
{
	const ggml_tensor *x = dst->src[0], *g = dst->src[1];
	GGML_ASSERT(x->nb[0] == sizeof(float) && g->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
	const int64_t E = x->ne[0], hc = x->ne[1], T = x->ne[2];
	const float scale = 1.0f / static_cast<float>(hc);
	// from one stream to the next, in floats
	const int64_t x_stream = static_cast<int64_t>(x->nb[1] / sizeof(float));
	const int64_t g_stream = static_cast<int64_t>(g->nb[1] / sizeof(float));
	// the threads take equal ranges of the E * T outputs (a decode step has one token)
	const int64_t lo = E * T * ith / nth, hi = E * T * (ith + 1) / nth;
	for (int64_t it = lo / E; it < T && it * E < hi; it++) {
		const float *xt = data_at<const float>(x, span(x, 2, it));
		const float *gt = data_at<const float>(g, span(g, 2, it));
		float *d = data_at<float>(dst, span(dst, 1, it));
		for (int64_t i0 = std::max(lo - it * E, int64_t{ 0 }); i0 < std::min(hi - it * E, E); i0++) {
			float sum = 0.0f;
			for (int64_t ih = 0; ih < hc; ih++) {
				const float xv = xt[i0 + ih * x_stream];
				const float gv = gt[i0 + ih * g_stream];
				const float wv = 1.0f / (1.0f + expf(-gv));
				sum += xv * wv;
			}
			d[i0] = scale * sum;
		}
	}
}

ggml_tensor *ModelOps::watch(ggml_tensor *t, const char *name, int il)
{
	if (watched_tensors) {
		std::string n = il >= 0 ? std::format("{}-{}", name, il) : std::string(name);
		ggml_tensor *keep = t->view_src ? ggml_cont(ctx, t) : t;
		ggml_set_name(keep, n.c_str());
		ggml_set_output(keep);
		watched_tensors->push_back({ n, keep });
	}
	return t;
}

ggml_tensor *ModelOps::norm(ggml_tensor *x, ggml_tensor *w) { return ggml_mul(ctx, ggml_rms_norm(ctx, x, hp.eps), w); }

ggml_tensor *ModelOps::grouped_norm(ggml_tensor *x, ggml_tensor *w)
{
	ggml_tensor *t = ggml_reshape_3d(ctx, x, hp.n_embd, hp.hc, T);
	return ggml_mul(ctx, ggml_rms_norm(ctx, t, hp.eps), ggml_reshape_2d(ctx, w, hp.n_embd, hp.hc));
}

ModelOps::Mix ModelOps::hc_mix(
	ggml_tensor *x, ggml_tensor *w_norm, ggml_tensor *w_down, ggml_tensor *w_up, int watched_il)
{
	constexpr int64_t share_lo = 0;  // all of n_embd
	ggml_tensor *xn = hc_norm(x, w_norm, watched_il);
	return hc_up(xn, hc_down(xn, w_down, share_lo), w_up, share_lo, watched_il);
}

ggml_tensor *ModelOps::hc_head_mix(ggml_tensor *x, ggml_tensor *w_norm, ggml_tensor *w_down, ggml_tensor *w_up)
{
	const int hc = hp.hc;
	ggml_tensor *xn = hc_norm(x, w_norm);
	ggml_tensor *gate = ggml_mul_mat(ctx, w_up, ggml_silu(ctx, hc_down(xn, w_down)));
	ggml_tensor *gated = ggml_reshape_3d(ctx, ggml_mul(ctx, xn, ggml_sigmoid(ctx, gate)), hp.n_embd, hc, T);
	ggml_tensor *mixed = ggml_cont(ctx, ggml_view_2d(ctx, gated, hp.n_embd, T, gated->nb[2], 0));
	for (int64_t c = 1; c < hc; c++)
		mixed = ggml_add(ctx, mixed, ggml_view_2d(ctx, gated, hp.n_embd, T, gated->nb[2], span(gated, 1, c)));
	return ggml_scale(ctx, mixed, 1.0f / static_cast<float>(hc));
}

ggml_tensor *ModelOps::hc_norm(ggml_tensor *x, ggml_tensor *w_norm, int watched_il)
{
	ggml_tensor *xn = ggml_reshape_2d(ctx, grouped_norm(x, w_norm), int64_t{ hp.hc } * hp.n_embd, T);
	return watched_il >= 0 ? watch(xn, "hc_norm", watched_il) : xn;
}

ggml_tensor *ModelOps::hc_down(ggml_tensor *xn, ggml_tensor *w_down, int64_t share_lo)
{
	const int hc = hp.hc;
	const int64_t n = w_down->ne[0] / hc;  // the share of n_embd projected
	GGML_ASSERT(n * hc == w_down->ne[0] && share_lo >= 0 && share_lo + n <= hp.n_embd);
	if (n < hp.n_embd) {  // the share's inputs of every stream, as split_ranges cuts w_down
		ggml_tensor *x3 = ggml_reshape_3d(ctx, xn, hp.n_embd, hc, T);
		x3 = ggml_view_3d(ctx, x3, n, hc, T, x3->nb[1], x3->nb[2], ggml_row_size(x3->type, share_lo));
		xn = ggml_reshape_2d(ctx, ggml_cont(ctx, x3), n * hc, T);
	}
	return ggml_scale(ctx, ggml_mul_mat(ctx, w_down, xn), 1.0f / static_cast<float>(hc));
}

ModelOps::Mix ModelOps::hc_up(ggml_tensor *xn, ggml_tensor *li, ggml_tensor *w_up, int64_t share_lo, int watched_il)
{
	auto pr = [&](ggml_tensor *t, const char *n) { return watched_il >= 0 ? watch(t, n, watched_il) : t; };
	const int hc = hp.hc;
	const int64_t n = w_up->ne[1] / hc;  // the share of n_embd mixed
	GGML_ASSERT(n * hc == w_up->ne[1] && share_lo >= 0 && share_lo + n <= hp.n_embd);
	const int64_t n_lo = li->ne[0] - hc;
	ggml_tensor *lo = ggml_view_2d(ctx, li, n_lo, T, li->nb[1], 0);
	ggml_tensor *inject = ggml_view_2d(ctx, li, hc, T, li->nb[1], ggml_row_size(li->type, n_lo));
	ggml_tensor *gate = pr(ggml_mul_mat(ctx, w_up, ggml_silu(ctx, lo)), "hc_gate");
	// ggml_dsv4_hc_pre_gated(x, gate, 1 / hc), faster (hc_pre_rows)
	ggml_tensor *x3 = ggml_reshape_3d(ctx, xn, hp.n_embd, hc, T);
	if (n < hp.n_embd)  // the share's columns of every stream
		x3 = ggml_view_3d(ctx, x3, n, hc, T, x3->nb[1], x3->nb[2], ggml_row_size(x3->type, share_lo));
	ggml_tensor *args[2] = { x3, ggml_reshape_3d(ctx, gate, n, hc, T) };
	ggml_tensor *mixed =
		ggml_custom_4d(ctx, GGML_TYPE_F32, n, T, 1, 1, args, 2, hc_pre_rows, GGML_N_TASKS_MAX, nullptr);
	return { pr(mixed, "hc_mixed"), inject };
}

ggml_tensor *ModelOps::hc_combine(ggml_tensor *res, ggml_tensor *block, ggml_tensor *inject)
{
	ggml_tensor *w = ggml_scale(ctx, ggml_sigmoid(ctx, inject), 2.0f);
	ggml_tensor *args[3] = { block, res, w };  // ggml_dsv4_hc_post(block, res, w), faster (hc_post_rows)
	return ggml_custom_4d(ctx, GGML_TYPE_F32, hp.n_embd, res->ne[1], block->ne[1], 1, args, 3, hc_post_rows,
		GGML_N_TASKS_MAX, nullptr);
}

ModelOps::MoeRoute ModelOps::route_logits(ggml_tensor *logits, int il)
{
	const int n_used = hp.n_used;
	ggml_tensor *probs = watch(ggml_soft_max(ctx, logits), "ffn_moe_probs", il);
	ggml_tensor *sel = ggml_argsort_top_k(ctx, probs, n_used);  // [n_used, T]
	ggml_tensor *wts = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, hp.n_expert, T), sel);
	wts = ggml_reshape_2d(ctx, wts, n_used, T);
	ggml_tensor *sum = ggml_clamp(ctx, ggml_sum_rows(ctx, wts), 6.103515625e-5f, INFINITY);
	wts = ggml_reshape_3d(ctx, watch(ggml_div(ctx, wts, sum), "ffn_moe_weights_norm", il), 1, n_used, T);
	if (hp.w_scale != 0.0f && hp.w_scale != 1.0f)
		wts = ggml_scale(ctx, wts, hp.w_scale);
	return { sel, wts };
}

ggml_tensor *ModelOps::experts(const LayerWeights &l, ggml_tensor *x, ggml_tensor *ids, ggml_tensor *wts, int il)
{
	const int64_t n = ids->ne[0];
	ggml_tensor *x3 = ggml_reshape_3d(ctx, x, hp.n_embd, 1, T);
	ggml_tensor *up = watch(ggml_mul_mat_id(ctx, l.up_exps, x3, ids), "ffn_moe_up", il);
	ggml_tensor *gt = watch(ggml_mul_mat_id(ctx, l.gate_exps, x3, ids), "ffn_moe_gate", il);
	ggml_tensor *sw = watch(ggml_swiglu_split(ctx, gt, up), "ffn_moe_swiglu", il);
	ggml_tensor *ex = watch(ggml_mul_mat_id(ctx, l.down_exps, sw, ids), "ffn_moe_down", il);  // [n_embd, n, T]
	ex = watch(ggml_mul(ctx, ex, wts), "ffn_moe_weighted", il);
	ggml_tensor *out = ggml_view_2d(ctx, ex, hp.n_embd, T, ex->nb[2], 0);
	for (int64_t e = 1; e < n; e++)
		out = ggml_add(ctx, out, ggml_view_2d(ctx, ex, hp.n_embd, T, ex->nb[2], span(ex, 1, e)));
	return watch(out, "ffn_moe_out", il);
}

ggml_tensor *ModelOps::shared(const LayerWeights &l, ggml_tensor *x, int il)
{
	ggml_tensor *sh = ggml_mul_mat(
		ctx, l.down_sh, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, l.gate_sh, x), ggml_mul_mat(ctx, l.up_sh, x)));
	return watch(ggml_mul(ctx, sh, ggml_sigmoid(ctx, ggml_mul_mat(ctx, l.gate_inp_sh, x))), "ffn_shexp_gated", il);
}

ggml_tensor *ModelOps::l2norm(ggml_tensor *x)
{
	const float n = static_cast<float>(x->ne[0]);
	return ggml_scale(ctx, ggml_rms_norm(ctx, x, hp.eps / n), 1.0f / sqrtf(n));
}

ggml_tensor *ModelOps::with_history(ggml_tensor *state, ggml_tensor *x3, std::vector<ggml_tensor *> &stores)
{
	const int64_t cols = state->ne[0], C = state->ne[1];
	ggml_tensor *s3 = ggml_reshape_3d(ctx, state, cols, C, 1);
	ggml_tensor *in = ggml_concat(ctx, s3, ggml_transpose(ctx, x3), 0);
	ggml_tensor *tail = ggml_view_3d(ctx, in, cols, C, 1, in->nb[1], in->nb[2], ggml_row_size(in->type, T));
	stores.push_back(ggml_cpy(ctx, tail, s3));
	return in;
}

ModelOps::DeltaNetInputs ModelOps::deltanet_in(const LayerWeights &l, ggml_tensor *x, int il)
{
	const int64_t S = hp.ssm_state, Hv = hp.ssm_vheads, qkv = hp.qkv_dim();
	ggml_tensor *qkvz = watch(ggml_mul_mat(ctx, l.qkvz, x), "linear_attn_qkvz", il);  // [qkv + S*Hv, T]
	ggml_tensor *qkv3 = ggml_view_3d(ctx, qkvz, qkv, T, 1, qkvz->nb[1], qkvz->nb[2], 0);
	ggml_tensor *z = ggml_view_2d(ctx, qkvz, S * Hv, T, qkvz->nb[1], ggml_row_size(qkvz->type, qkv));
	ggml_tensor *ba = ggml_mul_mat(ctx, l.ba, x);  // [2*Hv, T]
	ggml_tensor *beta = ggml_view_4d(ctx, ba, 1, Hv, T, 1, ggml_element_size(ba), ba->nb[1], ba->nb[2], 0);
	ggml_tensor *alpha = ggml_view_3d(ctx, ba, Hv, T, 1, ba->nb[1], ba->nb[2], ggml_row_size(ba->type, Hv));
	beta = ggml_sigmoid(ctx, beta);
	ggml_tensor *g = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, l.ssm_dt)), l.ssm_a);
	g = ggml_reshape_4d(ctx, g, 1, Hv, T, 1);
	return { qkv3, z, g, beta };
}

ggml_tensor *ModelOps::deltanet_recur(const LayerWeights &l, KvCache &kv, int il, ggml_tensor *qkv3, ggml_tensor *g,
	ggml_tensor *beta, std::vector<ggml_tensor *> &stores)
{
	const int64_t S = hp.ssm_state, Hk = hp.ssm_kheads, Hv = hp.ssm_vheads;
	ggml_tensor *conv_in = with_history(kv.conv[il], qkv3, stores);
	ggml_tensor *co = watch(ggml_silu(ctx, ggml_ssm_conv(ctx, conv_in, l.conv1d)), "conv_output_silu", il);
	const size_t nb1 = co->nb[1], nb2 = co->nb[2];  // co: [hp.qkv_dim(), T, 1]
	ggml_tensor *q = ggml_view_4d(ctx, co, S, Hk, T, 1, ggml_row_size(co->type, S), nb1, nb2, 0);
	ggml_tensor *k = ggml_view_4d(
		ctx, co, S, Hk, T, 1, ggml_row_size(co->type, S), nb1, nb2, ggml_row_size(co->type, S * Hk));
	ggml_tensor *v = ggml_view_4d(
		ctx, co, S, Hv, T, 1, ggml_row_size(co->type, S), nb1, nb2, ggml_row_size(co->type, 2 * S * Hk));
	q = watch(l2norm(q), "q_conv_predelta", il);
	k = watch(l2norm(k), "k_conv_predelta", il);
	ggml_tensor *s4 = ggml_reshape_4d(ctx, kv.ssm[il], S, S, Hv, 1);
	ggml_tensor *r = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, s4, nullptr, nullptr, nullptr, nullptr, false);
	ggml_tensor *o = ggml_view_4d(ctx, r, S, Hv, T, 1, ggml_row_size(r->type, S), ggml_row_size(r->type, S * Hv),
		ggml_row_size(r->type, S * Hv * T), 0);
	ggml_tensor *ns = ggml_view_4d(ctx, r, S, S, Hv, 1, ggml_row_size(r->type, S), ggml_row_size(r->type, S * S),
		ggml_row_size(r->type, S * S * Hv), ggml_row_size(r->type, S * Hv * T));
	watch(o, "attn_output", il);
	stores.push_back(ggml_cpy(ctx, ns, s4));
	return o;
}

ggml_tensor *ModelOps::deltanet(
	const LayerWeights &l, KvCache &kv, int il, ggml_tensor *x, std::vector<ggml_tensor *> &stores)
{
	const int64_t S = hp.ssm_state, Hv = hp.ssm_vheads;
	const DeltaNetInputs d = deltanet_in(l, x, il);
	ggml_tensor *o = deltanet_recur(l, kv, il, d.qkv3, d.g, d.beta, stores);
	ggml_tensor *z4 = ggml_view_4d(ctx, d.z, S, Hv, T, 1, ggml_row_size(d.z->type, S), d.z->nb[1], d.z->nb[2], 0);
	ggml_tensor *on = ggml_mul(ctx, norm(o, l.ssm_norm), ggml_sigmoid(ctx, z4));
	ggml_tensor *fo = watch(ggml_reshape_2d(ctx, on, S * Hv, T), "final_output", il);
	return watch(ggml_mul_mat(ctx, l.ssm_out, fo), "linear_attn_out", il);
}

ggml_tensor *ModelOps::rope(ggml_tensor *x, ggml_tensor *pos)
{
	int sec[4] = { hp.sections[0], hp.sections[1], hp.sections[2], hp.sections[3] };
	return ggml_rope_multi(ctx, x, pos, nullptr, hp.n_rot, sec, GGML_ROPE_TYPE_IMROPE, 0, hp.rope_base, 1.0f, 0.0f,
		1.0f, 32.0f, 1.0f);
}

ggml_tensor *ModelOps::qsa_mask(ggml_cgraph *gf, const LayerWeights &l, KvCache &kv, int il, ggml_tensor *x,
	ggml_tensor *pos, const QsaInputs &qi, int n_kv)
{
	const int D = hp.idx_dim, H = hp.idx_heads, kp = hp.kpool;
	ggml_tensor *k_raw = watch(ggml_mul_mat(ctx, l.idx_k, x), "indexer_k_raw", il);  // [D, T]
	ggml_tensor *raw = ggml_set_rows(ctx, kv.idx_raw[il], k_raw, qi.k_idxs);         // reads below go through it
	ggml_build_forward_expand(gf, raw);
	ggml_tensor *pool = kv.idx_pool[il];
	if (qi.n_new > 0) {  // pool the blocks this step completes: mean, norm, rope at the first member
		ggml_tensor *rows = ggml_reshape_3d(ctx, ggml_get_rows(ctx, raw, qi.new_cells), D, kp, qi.n_new);
		ggml_tensor *sum = nullptr;
		for (int64_t i = 0; i < kp; i++) {
			ggml_tensor *member = ggml_view_2d(ctx, rows, D, qi.n_new, rows->nb[2], span(rows, 1, i));
			sum = sum ? ggml_add(ctx, sum, member) : ggml_cont(ctx, member);
		}
		ggml_tensor *pk = norm(ggml_scale(ctx, sum, 1.0f / static_cast<float>(kp)), l.idx_k_norm);
		pk = ggml_reshape_2d(ctx, rope(ggml_reshape_3d(ctx, pk, D, 1, qi.n_new), qi.new_pos), D, qi.n_new);
		watch(pk, "indexer_pool_k_new", il);
		pool = ggml_set_rows(ctx, pool, pk, qi.new_rows);
		ggml_build_forward_expand(gf, pool);
	}
	ggml_tensor *keys = ggml_reshape_3d(ctx, ggml_get_rows(ctx, pool, qi.pool_ids), D, 1, qi.n_pool);
	ggml_tensor *q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.idx_q, x), D, H, T);
	q = watch(rope(norm(q, l.idx_q_norm), pos), "indexer_q", il);
	ggml_tensor *w =
		ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T), 1.0f / sqrtf(static_cast<float>(D)));
	ggml_tensor *score = watch(ggml_lightning_indexer(ctx, q, keys, w, qi.pool_mask), "indexer_score", il);
	ggml_tensor *top = ggml_top_k(ctx, score, qi.n_top);
	ggml_tensor *keep = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n_kv), 0.0f);
	return ggml_top_k_mask(ctx, keep, top, score, qi.pool_idxs, qi.tail_idxs);  // F16 [n_kv, T]
}

ggml_tensor *ModelOps::attention(ggml_cgraph *gf, const LayerWeights &l, KvCache &kv, int il, ggml_tensor *x,
	ggml_tensor *pos, ggml_tensor *mask, ggml_tensor *kv_idx, int n_kv, const QsaInputs &qi)
{
	const int64_t D = hp.head_dim, H = hp.n_head, Hkv = hp.n_head_kv;
	if (hp.is_qsa(il))
		mask = qsa_mask(gf, l, kv, il, x, pos, qi, n_kv);
	ggml_tensor *qg = ggml_mul_mat(ctx, l.wq, x);              // [2*D*H, T]
	const size_t head_bytes = ggml_row_size(qg->type, 2 * D);  // a head's q, then its gate
	ggml_tensor *q = ggml_view_3d(ctx, qg, D, H, T, head_bytes, qg->nb[1], 0);
	q = norm(q, l.q_norm);
	ggml_tensor *gate = ggml_cont_2d(
		ctx, ggml_view_3d(ctx, qg, D, H, T, head_bytes, qg->nb[1], ggml_row_size(qg->type, D)), D * H, T);
	ggml_tensor *k = norm(ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.wk, x), D, Hkv, T), l.k_norm);
	ggml_tensor *v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.wv, x), D, Hkv, T);
	q = watch(rope(q, pos), "Qcur", il);
	k = watch(rope(k, pos), "Kcur", il);
	watch(v, "Vcur", il);
	ggml_tensor *kc = kv.k[il], *vc = kv.v[il];
	// store this step's keys and values first: the attention below reads the cache
	ggml_build_forward_expand(gf, ggml_set_rows(ctx, kc, ggml_reshape_2d(ctx, k, D * Hkv, T), kv_idx));
	ggml_build_forward_expand(gf, ggml_set_rows(ctx, vc, ggml_reshape_2d(ctx, v, D * Hkv, T), kv_idx));
	ggml_tensor *kview = ggml_permute(
		ctx, ggml_view_3d(ctx, kc, D, Hkv, n_kv, ggml_row_size(kc->type, D), kc->nb[1], 0), 0, 2, 1, 3);
	ggml_tensor *vview = ggml_permute(
		ctx, ggml_view_3d(ctx, vc, D, Hkv, n_kv, ggml_row_size(vc->type, D), vc->nb[1], 0), 0, 2, 1, 3);
	ggml_tensor *a = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), kview, vview, mask,
		1.0f / sqrtf(static_cast<float>(D)), 0.0f, 0.0f);
	a = watch(ggml_reshape_2d(ctx, a, D * H, T), "attn_pregate", il);
	return watch(ggml_mul_mat(ctx, l.wo, ggml_mul(ctx, a, ggml_sigmoid(ctx, gate))), "attn_output", il);
}

ggml_tensor *ModelOps::ple(
	const LayerWeights &l, KvCache &kv, ggml_tensor *emb, ggml_tensor *res, std::vector<ggml_tensor *> &stores)
{
	ggml_tensor *key = grouped_norm(ggml_mul_mat(ctx, l.ple_key, emb), l.ple_norm_key);
	ggml_tensor *value = ggml_mul_mat(ctx, l.ple_value, emb);
	ggml_tensor *query = grouped_norm(res, l.ple_norm_query);
	ggml_tensor *s = ggml_scale(
		ctx, ggml_sum_rows(ctx, ggml_mul(ctx, key, query)), 1.0f / sqrtf(static_cast<float>(hp.n_embd)));
	return ple_rest(l, kv, value, s, res, stores);
}

ModelOps::PlePart ModelOps::ple_part(const LayerWeights &l, ggml_tensor *emb, ggml_tensor *res, int64_t share_lo)
{
	const int64_t hc = hp.hc;
	const int64_t n = l.ple_value->ne[1];  // the share of n_embd
	GGML_ASSERT(l.ple_key->ne[1] == n * hc && share_lo >= 0 && share_lo + n <= hp.n_embd);
	ggml_tensor *key = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.ple_key, emb), n, hc, T);
	ggml_tensor *query = grouped_norm(res, l.ple_norm_query);  // every stream whole: its norm is of the stream
	query = ggml_view_3d(ctx, query, n, hc, T, query->nb[1], query->nb[2], ggml_row_size(query->type, share_lo));
	ggml_tensor *w = ggml_reshape_2d(ctx, l.ple_norm_key, hp.n_embd, hc);
	w = ggml_cont(ctx, ggml_view_2d(ctx, w, n, hc, w->nb[1], ggml_row_size(w->type, share_lo)));
	ggml_tensor *sq = ggml_sum_rows(ctx, ggml_sqr(ctx, key));                           // [1, hc, T]
	ggml_tensor *kq = ggml_sum_rows(ctx, ggml_mul(ctx, ggml_mul(ctx, key, w), query));  // [1, hc, T]
	return { ggml_mul_mat(ctx, l.ple_value, emb), ggml_reshape_2d(ctx, ggml_concat(ctx, sq, kq, 1), 2 * hc, T) };
}

ggml_tensor *ModelOps::ple_score(ggml_tensor *sums)
{
	const int hc = hp.hc;
	ggml_tensor *sq = ggml_cont(ctx, ggml_view_2d(ctx, sums, hc, T, sums->nb[1], 0));
	ggml_tensor *kq = ggml_cont(ctx, ggml_view_2d(ctx, sums, hc, T, sums->nb[1], ggml_row_size(sums->type, hc)));
	// the key's RMS norm, sqrt(mean of the squares + eps), as ggml_rms_norm's; the score's 1 / sqrt(n_embd)
	ggml_tensor *rms = ggml_sqrt(ctx, ggml_scale_bias(ctx, sq, 1.0f / static_cast<float>(hp.n_embd), hp.eps));
	ggml_tensor *s = ggml_scale(ctx, ggml_div(ctx, kq, rms), 1.0f / sqrtf(static_cast<float>(hp.n_embd)));
	return ggml_reshape_3d(ctx, s, 1, hc, T);
}

ggml_tensor *ModelOps::ple_rest(const LayerWeights &l, KvCache &kv, ggml_tensor *value, ggml_tensor *s,
	ggml_tensor *res, std::vector<ggml_tensor *> &stores)
{
	const int64_t hc = hp.hc, hc_dim = hc * hp.n_embd;
	ggml_tensor *mag = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, s), 1e-6f, INFINITY));
	ggml_tensor *gate = ggml_sigmoid(ctx, ggml_mul(ctx, ggml_sgn(ctx, s), mag));
	ggml_tensor *v3 = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, value, hp.n_embd, 1, T), hp.n_embd, hc, T, 1);
	ggml_tensor *gated = ggml_mul(ctx, v3, gate);  // [n_embd, hc, T]
	ggml_tensor *normd = ggml_reshape_3d(
		ctx, grouped_norm(ggml_reshape_2d(ctx, gated, hc_dim, T), l.ple_norm_conv), hc_dim, T, 1);
	ggml_tensor *padded = with_history(kv.ple_hist, normd, stores);  // [hist + T, hc_dim, 1]
	ggml_tensor *co = ggml_reshape_3d(ctx, ggml_silu(ctx, ple_conv(padded, l.ple_conv1d)), hp.n_embd, hc, T);
	return ggml_add(ctx, res, ggml_add(ctx, gated, co));
}

ggml_tensor *ModelOps::ple_conv(ggml_tensor *padded, ggml_tensor *w)
{
	const int64_t C = w->ne[1];
	GGML_ASSERT(w->ne[0] == hp.ple_conv_k && padded->ne[1] == C &&
		padded->ne[0] == T + hp.ple_ngram * (hp.ple_conv_k - 1));
	ggml_tensor *args[2] = { padded, w };
	return ggml_custom_4d(ctx, GGML_TYPE_F32, C, T, 1, 1, args, 2, ple_conv_rows, GGML_N_TASKS_MAX, nullptr);
}

ggml_tensor *head_input_graph(ModelOps &g, const Model &m, ggml_tensor *res, bool all_positions)
{
	const int T = common::narrow<int>(res->ne[2]);
	const int head_T = all_positions ? T : 1;
	ggml_tensor *r = res;
	if (head_T < T)  // the last position alone
		r = ggml_view_3d(g.ctx, res, g.hp.n_embd, g.hp.hc, 1, res->nb[1], res->nb[2], span(res, 2, T - 1));
	ModelOps hg{ g.ctx, g.hp, head_T, g.watched_tensors };
	return g.watch(hg.hc_head_mix(ggml_cont(g.ctx, r), m.out_norm, m.out_down, m.out_up), "result_norm");
}

ggml_tensor *head_rows_graph(ModelOps &g, const Model &m, ggml_tensor *input)
{
	return g.watch(ggml_mul_mat(g.ctx, m.output, input), "result_output");
}

// (ggml's custom op keeps its function first in the op's parameters: ggml-impl.h, ggml_custom_op_params)
const char *custom_op_name(const ggml_tensor *t)
{
	if (t->op != GGML_OP_CUSTOM)
		return nullptr;
	ggml_custom_op_t f;
	memcpy(static_cast<void *>(&f), t->op_params, sizeof(f));
	return f == hc_post_rows ? "hc_post" : f == hc_pre_rows ? "hc_pre" : f == ple_conv_rows ? "ple_conv" : nullptr;
}

}  // namespace model
