#include "model/graph.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "base/util.h"
#include "ggml-cpu.h"

// ggml's DSV4_HC_POST and DSV4_HC_PRE (gated) on the CPU, faster: every output element is the same
// arithmetic in the same order as ggml's, but the loops go row by row, without the 64-bit division
// and remainder per element that take most of ggml's time (docs/results/speed.md, Hyper-connection ops).

// dst [n_embd, hc, T] = x [n_embd, T] * post [hc, T] + residual [n_embd, hc, T], stream by stream. The
// product and the sum are rounded each (no fused multiply-add): ggml computes them in different
// blocks of code, which the compiler does not fuse.
__attribute__((optimize("fp-contract=off"))) static void hc_post_rows(ggml_tensor *dst, int ith, int nth, void *)
{
	const ggml_tensor *x = dst->src[0], *res = dst->src[1], *post = dst->src[2];
	GGML_ASSERT(x->nb[0] == sizeof(float) && res->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
	const int64_t E = x->ne[0], hc = res->ne[1], T = x->ne[1], rows = hc * T;
	for (int64_t r = rows * ith / nth; r < rows * (ith + 1) / nth; r++) {
		const int64_t ih = r % hc, it = r / hc;
		const float *xr = (const float *)((const char *)x->data + it * x->nb[1]);
		const float *rr = (const float *)((const char *)res->data + ih * res->nb[1] + it * res->nb[2]);
		float *d = (float *)((char *)dst->data + ih * dst->nb[1] + it * dst->nb[2]);
		const float pv = *(const float *)((const char *)post->data + ih * post->nb[0] + it * post->nb[1]);
		for (int64_t i0 = 0; i0 < E; i0++) {
			float sum = xr[i0] * pv;
			sum += rr[i0];
			d[i0] = sum;
		}
	}
}

// dst [n, T] = 1/hc * sum over the streams of x [n, hc, T] * sigmoid(gate [n, hc, T]); n: n_embd, or a share of it
// (x a view of those columns of every stream)
static void hc_pre_rows(ggml_tensor *dst, int ith, int nth, void *)
{
	const ggml_tensor *x = dst->src[0], *g = dst->src[1];
	GGML_ASSERT(x->nb[0] == sizeof(float) && g->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
	const int64_t E = x->ne[0], hc = x->ne[1], T = x->ne[2];
	const float scale = 1.0f / hc;
	// the threads take equal ranges of the E * T outputs (a decode step has one token)
	const int64_t lo = E * T * ith / nth, hi = E * T * (ith + 1) / nth;
	for (int64_t it = lo / E; it < T && it * E < hi; it++) {
		float *d = (float *)((char *)dst->data + it * dst->nb[1]);
		for (int64_t i0 = std::max(lo - it * E, (int64_t)0); i0 < std::min(hi - it * E, E); i0++) {
			float sum = 0.0f;
			for (int64_t ih = 0; ih < hc; ih++) {
				const float xv = *(const float *)((const char *)x->data + i0 * x->nb[0] + ih * x->nb[1] + it * x->nb[2]);
				const float gv = *(const float *)((const char *)g->data + i0 * g->nb[0] + ih * g->nb[1] + it * g->nb[2]);
				const float wv = 1.0f / (1.0f + expf(-gv));
				sum += xv * wv;
			}
			d[i0] = scale * sum;
		}
	}
}

// The PLE layer's convolution (G::ple_conv): dst [C, T] of x [L, C] (a channel's history and its T new values in a
// row, L = T + d (K - 1)) and the kernel w [K, C] (BF16), dst[c, t] = sum over k < K of w[k, c] x[t + k d, c]; the
// dilation d in userdata. llama.cpp computes it as im2col, then a product of K-long rows for every channel and
// position, in which ggml makes each input BF16 (the type's from_float, called here too) and takes each output's dot
// product of the kernel's row and those K inputs (ggml_vec_dot_bf16, whose SIMD loops take 32 or 64 at a time on
// x86: at K < 32 its scalar loop alone, each product of two BF16 values made in float and summed in double from 0,
// in k's order): the same arithmetic in the same order, so the same bits (model-tests checks them against ggml's).
// ggml's time went to the product's work a row, C x T rows of one dot product each (docs/compute.md). It holds no
// memory but its stack: inputs are made BF16 and back CONV_TILE at a time (each value alone: the same bits however
// many at once), so what a step holds is its graphs' buffers (model/budget.h counts them). A channel's inputs are its
// row of x, the rows one after another: as many whole rows as a tile holds at once (a step's: 10 to 17 inputs a
// channel, so 240 to 256 channels a call), or a channel's row a tile of positions at a time if it is longer.
constexpr int64_t CONV_TILE = 4096;
__attribute__((optimize("fp-contract=off"))) static void ple_conv_rows(ggml_tensor *dst, int ith, int nth, void *ud)
{
	const ggml_tensor *x = dst->src[0], *w = dst->src[1];
	const int64_t d = (int64_t)(intptr_t)ud, K = w->ne[0], C = w->ne[1], T = dst->ne[1], L = x->ne[0];
	const int64_t span = d * (K - 1);	// the inputs an output reaches beyond its own position
	GGML_ASSERT(x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32);
	GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(w) && ggml_is_contiguous(dst));
	GGML_ASSERT(x->ne[1] == C && dst->ne[0] == C && L == T + span && K <= 16 && span < CONV_TILE);
	const int64_t c0 = C * ith / nth, c1 = C * (ith + 1) / nth;
	const bool rows = L <= CONV_TILE;	// whole rows at a time
	const int64_t g = rows ? std::min(CONV_TILE / L, CONV_TILE / K) : 1;	// channels at a time
	const int64_t tile = rows ? T : CONV_TILE - span;			// a channel's outputs at a time
	const auto to_bf16 = ggml_get_type_traits_cpu(GGML_TYPE_BF16)->from_float;
	ggml_bf16_t xb[CONV_TILE];
	float xf[CONV_TILE], wf[CONV_TILE];
	float *out = (float *)dst->data;
	for (int64_t cg = c0; cg < c1; cg += g) {
		const int64_t ng = std::min(g, c1 - cg);
		ggml_cpu_bf16_to_fp32((const ggml_bf16_t *)w->data + cg * K, wf, ng * K);
		for (int64_t t0 = 0; t0 < T; t0 += tile) {
			const int64_t n = std::min(tile, T - t0), len = (ng - 1) * L + n + span;	// (ng > 1: t0 0, n T)
			to_bf16((const float *)x->data + cg * L + t0, xb, len);
			ggml_cpu_bf16_to_fp32(xb, xf, len);
			for (int64_t c = cg; c < cg + ng; c++) {
				const float *xr = xf + (c - cg) * L, *wr = wf + (c - cg) * K;
				for (int64_t t = 0; t < n; t++) {
					double sum = 0;
					for (int64_t k = 0; k < K; k++) {
						const float p = wr[k] * xr[t + k * d];
						sum += (double)p;
					}
					out[(t0 + t) * C + c] = (float)sum;
				}
			}
		}
	}
}

QsaIn::Shape QsaIn::shape(const Hparams &hp, int n_past, int T)
{
	const int kp = hp.kpool, n_blocks = (n_past + T) / kp;
	Shape s;
	s.n_pool = std::max(64, (n_blocks + 1 + 63) / 64 * 64);	// llama.cpp's padding: at least one spare
	s.n_top = std::min(s.n_pool, hp.qsa_budget / kp);
	s.n_new = std::max(0, n_blocks - n_past / kp);		// blocks this step completes
	return s;
}

void QsaIn::build(ggml_context *ctx, const Hparams &hp, int n_past, int T, int n_kv)
{
	const int kp = hp.kpool;
	const Shape s = shape(hp, n_past, T);
	n_pool = s.n_pool;
	n_top = s.n_top;
	n_new = s.n_new;
	auto input = [&](ggml_type t, int64_t n0, int64_t n1 = 1) {
		ggml_tensor *x = n1 > 1 ? ggml_new_tensor_2d(ctx, t, n0, n1) : ggml_new_tensor_1d(ctx, t, n0);
		ggml_set_input(x);
		return x;
	};
	k_idxs = input(GGML_TYPE_I64, T);
	if (n_new > 0) {
		new_cells = input(GGML_TYPE_I32, kp * n_new);
		new_rows = input(GGML_TYPE_I64, n_new);
		new_pos = input(GGML_TYPE_I32, 4 * n_new);
	}
	pool_ids = input(GGML_TYPE_I32, n_pool);
	pool_idxs = input(GGML_TYPE_I32, kp, n_pool);
	pool_mask = input(GGML_TYPE_F16, n_pool, T);
	tail_idxs = input(GGML_TYPE_I32, kp - 1, T);
	fill(hp, n_past, T, n_kv);
}

void QsaIn::fill(const Hparams &hp, int n_past, int T, int n_kv)
{
	const int kp = hp.kpool, n_end = n_past + T, n_blocks = n_end / kp, b_lo = n_past / kp;
	const Shape s = shape(hp, n_past, T);
	if (s.n_pool != n_pool || s.n_new != n_new || s.n_top != n_top)
		die("QSA inputs of another shape (%d %d %d, made for %d %d %d)", s.n_pool, s.n_new, s.n_top, n_pool, n_new, n_top);
	k_idxs_v.clear();
	new_rows_v.clear();
	new_cells_v.clear();
	pool_ids_v.clear();
	pool_idxs_v.clear();
	tail_idxs_v.clear();
	pool_mask_v.clear();
	for (int i = 0; i < T; i++)
		k_idxs_v.push_back(n_past + i);
	if (n_new > 0) {
		new_pos_v.assign(4 * n_new, 0);
		for (int j = 0; j < n_new; j++) {
			const int b = b_lo + j;
			for (int k = 0; k < kp; k++)
				new_cells_v.push_back(kp * b + k);
			new_rows_v.push_back(b);
			for (int sct = 0; sct < 4; sct++)
				new_pos_v[sct * n_new + j] = kp * b;
		}
	}
	for (int b = 0; b < n_pool; b++) {
		pool_ids_v.push_back(b < n_blocks ? b : 0);
		for (int k = 0; k < kp; k++)
			pool_idxs_v.push_back(b < n_blocks ? kp * b + k : n_kv);
	}
	const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
	for (int t = 0; t < T; t++) {
		const int p = n_past + t, nv = std::min(n_blocks, (p + 1) / kp), n_tail = (p + 1) % kp;
		for (int b = 0; b < n_pool; b++)
			pool_mask_v.push_back(b < nv ? zero : ninf);
		for (int k = 0; k < kp - 1; k++)
			tail_idxs_v.push_back(k < n_tail ? p - k : n_kv);
	}
}

void QsaIn::set() const
{
	auto put = [](ggml_tensor *t, const void *data, size_t n) {
		if (t && t->buffer)
			ggml_backend_tensor_set(t, data, 0, n);
	};
	put(k_idxs, k_idxs_v.data(), k_idxs_v.size() * sizeof(int64_t));
	put(new_cells, new_cells_v.data(), new_cells_v.size() * sizeof(int32_t));
	put(new_rows, new_rows_v.data(), new_rows_v.size() * sizeof(int64_t));
	put(new_pos, new_pos_v.data(), new_pos_v.size() * sizeof(int32_t));
	put(pool_ids, pool_ids_v.data(), pool_ids_v.size() * sizeof(int32_t));
	put(pool_idxs, pool_idxs_v.data(), pool_idxs_v.size() * sizeof(int32_t));
	put(pool_mask, pool_mask_v.data(), pool_mask_v.size() * sizeof(ggml_fp16_t));
	put(tail_idxs, tail_idxs_v.data(), tail_idxs_v.size() * sizeof(int32_t));
}


// keep t for checking under llama.cpp's name for it ("<name>-<il>" inside a layer); free when off.
// A view gets a copy of its own: its memory is its source's, which the allocator may reuse once
// the source's last reader is done, whatever flags the view carries. The copies are added to
// the graph at the end (Runner::step), so the computation itself does not change.
ggml_tensor *G::probe(ggml_tensor *t, const char *name, int il)
{
	if (probes) {
		std::string n = il >= 0 ? strf("%s-%d", name, il) : std::string(name);
		ggml_tensor *keep = t->view_src ? ggml_cont(ctx, t) : t;
		ggml_set_name(keep, n.c_str());
		ggml_set_output(keep);
		probes->push_back({ n, keep });
	}
	return t;
}

ggml_tensor *G::norm(ggml_tensor *x, ggml_tensor *w)
{
	return ggml_mul(ctx, ggml_rms_norm(ctx, x, hp.eps), w);
}

// RMSNorm over one hc stream, then the [n_embd, hc] gamma (stored flat)
ggml_tensor *G::grouped_norm(ggml_tensor *x, ggml_tensor *w)
{
	ggml_tensor *t = ggml_reshape_3d(ctx, x, hp.n_embd, hp.hc, T);
	return ggml_mul(ctx, ggml_rms_norm(ctx, t, hp.eps), ggml_reshape_2d(ctx, w, hp.n_embd, hp.hc));
}

// hyper-connection pre-mix: [n_embd, hc, T] -> mixed [n_embd, T] and scatter weights [hc, T]
// fused: the sigmoid gate and the stream mean as one op, as llama.cpp does inside the layers.
// probe_il: probe hc_norm/hc_gate/hc_mixed of layer probe_il. Only the FFN mix is probed:
// llama.cpp gives both mixes of a layer the same names and dump-ref keeps the second one.
G::Mix G::hc_mix(ggml_tensor *x, ggml_tensor *w_norm, ggml_tensor *w_down, ggml_tensor *w_up, bool has_inject, bool fused,
		 int probe_il)
{
	ggml_tensor *xn = hc_norm(x, w_norm, probe_il);
	return hc_up(xn, hc_down(xn, w_down), w_up, has_inject, fused, probe_il);
}

ggml_tensor *G::hc_norm(ggml_tensor *x, ggml_tensor *w_norm, int probe_il)
{
	ggml_tensor *xn = ggml_reshape_2d(ctx, grouped_norm(x, w_norm), hp.hc * hp.n_embd, T);
	return probe_il >= 0 ? probe(xn, "hc_norm", probe_il) : xn;
}

ggml_tensor *G::hc_down(ggml_tensor *xn, ggml_tensor *w_down, int64_t share_lo)
{
	const int hc = hp.hc;
	const int64_t n = w_down->ne[0] / hc;	// the share of n_embd projected
	GGML_ASSERT(n * hc == w_down->ne[0] && share_lo >= 0 && share_lo + n <= hp.n_embd);
	if (n < hp.n_embd) {	// the share's inputs of every stream, as split_cut cuts w_down
		ggml_tensor *x3 = ggml_reshape_3d(ctx, xn, hp.n_embd, hc, T);
		x3 = ggml_view_3d(ctx, x3, n, hc, T, x3->nb[1], x3->nb[2], ggml_row_size(x3->type, share_lo));
		xn = ggml_reshape_2d(ctx, ggml_cont(ctx, x3), n * hc, T);
	}
	return ggml_scale(ctx, ggml_mul_mat(ctx, w_down, xn), 1.0f / hc);
}

G::Mix G::hc_up(ggml_tensor *xn, ggml_tensor *li, ggml_tensor *w_up, bool has_inject, bool fused, int probe_il,
		int64_t share_lo)
{
	auto pr = [&](ggml_tensor *t, const char *n) { return probe_il >= 0 ? probe(t, n, probe_il) : t; };
	const int hc = hp.hc;
	const int64_t n = w_up->ne[1] / hc;	// the share of n_embd mixed
	GGML_ASSERT(n * hc == w_up->ne[1] && share_lo >= 0 && share_lo + n <= hp.n_embd && (fused || n == hp.n_embd));
	ggml_tensor *lo, *inject = nullptr;
	if (has_inject) {
		const int64_t n_lo = li->ne[0] - hc;
		lo = ggml_view_2d(ctx, li, n_lo, T, li->nb[1], 0);
		inject = ggml_view_2d(ctx, li, hc, T, li->nb[1], ggml_row_size(li->type, n_lo));
	} else
		lo = li;
	ggml_tensor *gate = pr(ggml_mul_mat(ctx, w_up, ggml_silu(ctx, lo)), "hc_gate");
	if (fused) {		// ggml_dsv4_hc_pre_gated(x, gate, 1 / hc), faster (hc_pre_rows)
		ggml_tensor *x3 = ggml_reshape_3d(ctx, xn, hp.n_embd, hc, T);
		if (n < hp.n_embd)	// the share's columns of every stream
			x3 = ggml_view_3d(ctx, x3, n, hc, T, x3->nb[1], x3->nb[2], ggml_row_size(x3->type, share_lo));
		ggml_tensor *args[2] = { x3, ggml_reshape_3d(ctx, gate, n, hc, T) };
		return { pr(ggml_custom_4d(ctx, GGML_TYPE_F32, n, T, 1, 1, args, 2, hc_pre_rows, GGML_N_TASKS_MAX, nullptr),
			    "hc_mixed"),
			 inject };
	}
	ggml_tensor *gated = ggml_reshape_3d(ctx, ggml_mul(ctx, xn, ggml_sigmoid(ctx, gate)), hp.n_embd, hc, T);
	const size_t nb1 = ggml_row_size(gated->type, hp.n_embd) * hc;
	ggml_tensor *mixed = ggml_cont(ctx, ggml_view_2d(ctx, gated, hp.n_embd, T, nb1, 0));
	for (int c = 1; c < hc; c++)
		mixed = ggml_add(ctx, mixed, ggml_view_2d(ctx, gated, hp.n_embd, T, nb1,
							  ggml_row_size(gated->type, hp.n_embd) * c));
	return { ggml_scale(ctx, mixed, 1.0f / hc), inject };
}

// res + block * 2*sigmoid(inject), every stream with its own weight (one fused op)
ggml_tensor *G::hc_combine(ggml_tensor *res, ggml_tensor *block, ggml_tensor *inject)
{
	ggml_tensor *w = ggml_scale(ctx, ggml_sigmoid(ctx, inject), 2.0f);
	ggml_tensor *args[3] = { block, res, w };	// ggml_dsv4_hc_post(block, res, w), faster (hc_post_rows)
	return ggml_custom_4d(ctx, GGML_TYPE_F32, hp.n_embd, res->ne[1], block->ne[1], 1, args, 3, hc_post_rows,
			      GGML_N_TASKS_MAX, nullptr);
}

// the router: every token's n_used experts and their normalized weights
G::Route G::route(const LayerW &l, ggml_tensor *x, int il)
{
	return route_logits(ggml_mul_mat(ctx, l.gate_inp, x), il);
}

G::Route G::route_logits(ggml_tensor *logits, int il)
{
	const int n_used = hp.n_used;
	ggml_tensor *probs = probe(ggml_soft_max(ctx, logits), "ffn_moe_probs", il);
	ggml_tensor *sel = ggml_argsort_top_k(ctx, probs, n_used);			// [n_used, T]
	ggml_tensor *wts = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, hp.n_expert, T), sel);
	wts = ggml_reshape_2d(ctx, wts, n_used, T);
	ggml_tensor *sum = ggml_clamp(ctx, ggml_sum_rows(ctx, wts), 6.103515625e-5f, INFINITY);
	wts = ggml_reshape_3d(ctx, probe(ggml_div(ctx, wts, sum), "ffn_moe_weights_norm", il), 1, n_used, T);
	if (hp.w_scale != 0.0f && hp.w_scale != 1.0f)
		wts = ggml_scale(ctx, wts, hp.w_scale);
	return { sel, wts };
}

// the routed experts: ids [n, T] of the stacked experts held, weights [1, n, T]; their weighted
// outputs added in order
ggml_tensor *G::experts(const LayerW &l, ggml_tensor *x, ggml_tensor *ids, ggml_tensor *wts, int il)
{
	const int n = ids->ne[0];
	ggml_tensor *x3 = ggml_reshape_3d(ctx, x, hp.n_embd, 1, T);
	ggml_tensor *up = probe(ggml_mul_mat_id(ctx, l.up_exps, x3, ids), "ffn_moe_up", il);
	ggml_tensor *gt = probe(ggml_mul_mat_id(ctx, l.gate_exps, x3, ids), "ffn_moe_gate", il);
	ggml_tensor *sw = probe(ggml_swiglu_split(ctx, gt, up), "ffn_moe_swiglu", il);
	ggml_tensor *ex = probe(ggml_mul_mat_id(ctx, l.down_exps, sw, ids), "ffn_moe_down", il);	// [n_embd, n, T]
	ex = probe(ggml_mul(ctx, ex, wts), "ffn_moe_weighted", il);
	ggml_tensor *out = ggml_view_2d(ctx, ex, hp.n_embd, T, ex->nb[2], 0);
	for (int e = 1; e < n; e++)
		out = ggml_add(ctx, out, ggml_view_2d(ctx, ex, hp.n_embd, T, ex->nb[2], e * ex->nb[1]));
	return probe(out, "ffn_moe_out", il);
}

// the shared expert (this node's rows of it if split), gated
ggml_tensor *G::shared(const LayerW &l, ggml_tensor *x, int il)
{
	ggml_tensor *sh = ggml_mul_mat(ctx, l.down_sh, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, l.gate_sh, x),
									   ggml_mul_mat(ctx, l.up_sh, x)));
	return probe(ggml_mul(ctx, sh, ggml_sigmoid(ctx, ggml_mul_mat(ctx, l.gate_inp_sh, x))), "ffn_shexp_gated", il);
}

ggml_tensor *G::ffn(const LayerW &l, ggml_tensor *x, int il)
{
	Route r = route(l, x, il);
	ggml_tensor *out = experts(l, x, r.sel, r.wts, il);
	return l.up_sh ? ggml_add(ctx, out, shared(l, x, il)) : out;
}

ggml_tensor *G::l2norm(ggml_tensor *x)
{
	const float n = x->ne[0];
	return ggml_scale(ctx, ggml_rms_norm(ctx, x, hp.eps / n), 1.0f / sqrtf(n));
}

// [state_cols, C] history + this step's [C, T] (as x, possibly a view) -> [state_cols + T, C];
// the last state_cols columns go back into the state
ggml_tensor *G::with_history(ggml_tensor *state, ggml_tensor *x3, std::vector<ggml_tensor *> &stores)
{
	const int64_t cols = state->ne[0], C = state->ne[1];
	ggml_tensor *s3 = ggml_reshape_3d(ctx, state, cols, C, 1);
	ggml_tensor *in = ggml_concat(ctx, s3, ggml_transpose(ctx, x3), 0);
	ggml_tensor *tail = ggml_view_3d(ctx, in, cols, C, 1, in->nb[1], in->nb[2], ggml_row_size(in->type, T));
	stores.push_back(ggml_cpy(ctx, tail, s3));
	return in;
}

G::DeltaIn G::deltanet_in(const LayerW &l, ggml_tensor *x, int il)
{
	const int S = hp.ssm_state, Hv = hp.ssm_vheads, qkv = hp.qkv_dim();
	ggml_tensor *qkvz = probe(ggml_mul_mat(ctx, l.qkvz, x), "linear_attn_qkvz", il);	// [qkv + S*Hv, T]
	ggml_tensor *qkv3 = ggml_view_3d(ctx, qkvz, qkv, T, 1, qkvz->nb[1], qkvz->nb[1] * T, 0);
	ggml_tensor *z = ggml_view_2d(ctx, qkvz, S * Hv, T, qkvz->nb[1], ggml_row_size(qkvz->type, qkv));
	ggml_tensor *ba = ggml_mul_mat(ctx, l.ba, x);					// [2*Hv, T]
	ggml_tensor *beta = ggml_view_4d(ctx, ba, 1, Hv, T, 1, ggml_element_size(ba), ba->nb[1], ba->nb[1] * T, 0);
	ggml_tensor *alpha = ggml_view_3d(ctx, ba, Hv, T, 1, ba->nb[1], ba->nb[1] * T, ggml_row_size(ba->type, Hv));
	beta = ggml_sigmoid(ctx, beta);
	ggml_tensor *g = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, l.ssm_dt)), l.ssm_a);
	g = ggml_reshape_4d(ctx, g, 1, Hv, T, 1);
	return { qkv3, z, g, beta };
}

ggml_tensor *G::deltanet_recur(const LayerW &l, State &st, int il, ggml_tensor *qkv3, ggml_tensor *g, ggml_tensor *beta,
			       std::vector<ggml_tensor *> &stores)
{
	const int S = hp.ssm_state, Hk = hp.ssm_kheads, Hv = hp.ssm_vheads, qkv = hp.qkv_dim();
	ggml_tensor *conv_in = with_history(st.conv[il], qkv3, stores);
	ggml_tensor *co = probe(ggml_silu(ctx, ggml_ssm_conv(ctx, conv_in, l.conv1d)), "conv_output_silu", il);
	const size_t nb1 = ggml_row_size(co->type, qkv);
	ggml_tensor *q = ggml_view_4d(ctx, co, S, Hk, T, 1, ggml_row_size(co->type, S), nb1, nb1 * T, 0);
	ggml_tensor *k = ggml_view_4d(ctx, co, S, Hk, T, 1, ggml_row_size(co->type, S), nb1, nb1 * T,
				      ggml_row_size(co->type, S * Hk));
	ggml_tensor *v = ggml_view_4d(ctx, co, S, Hv, T, 1, ggml_row_size(co->type, S), nb1, nb1 * T,
				      ggml_row_size(co->type, 2 * S * Hk));
	q = probe(l2norm(q), "q_conv_predelta", il);
	k = probe(l2norm(k), "k_conv_predelta", il);
	ggml_tensor *s4 = ggml_reshape_4d(ctx, st.ssm[il], S, S, Hv, 1);
	ggml_tensor *r = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, s4, nullptr, nullptr, nullptr, nullptr, false);
	ggml_tensor *o = ggml_view_4d(ctx, r, S, Hv, T, 1, ggml_row_size(r->type, S), ggml_row_size(r->type, S * Hv),
				      ggml_row_size(r->type, S * Hv * T), 0);
	ggml_tensor *ns = ggml_view_4d(ctx, r, S, S, Hv, 1, ggml_row_size(r->type, S), ggml_row_size(r->type, S * S),
				       ggml_row_size(r->type, S * S * Hv), ggml_row_size(r->type, S * Hv * T));
	probe(o, "attn_output", il);
	stores.push_back(ggml_cpy(ctx, ns, s4));
	return o;
}

ggml_tensor *G::deltanet(const LayerW &l, State &st, int il, ggml_tensor *x, std::vector<ggml_tensor *> &stores)
{
	const int S = hp.ssm_state, Hv = hp.ssm_vheads;
	const DeltaIn d = deltanet_in(l, x, il);
	ggml_tensor *o = deltanet_recur(l, st, il, d.qkv3, d.g, d.beta, stores);
	ggml_tensor *z4 = ggml_view_4d(ctx, d.z, S, Hv, T, 1, ggml_row_size(d.z->type, S), d.z->nb[1], d.z->nb[1] * T, 0);
	ggml_tensor *on = ggml_mul(ctx, norm(o, l.ssm_norm), ggml_sigmoid(ctx, z4));
	ggml_tensor *fo = probe(ggml_reshape_2d(ctx, on, S * Hv, T), "final_output", il);
	return probe(ggml_mul_mat(ctx, l.ssm_out, fo), "linear_attn_out", il);
}

ggml_tensor *G::rope(ggml_tensor *x, ggml_tensor *pos)
{
	int sec[4] = { hp.sections[0], hp.sections[1], hp.sections[2], hp.sections[3] };
	return ggml_rope_multi(ctx, x, pos, nullptr, hp.n_rot, sec, GGML_ROPE_TYPE_IMROPE, 0, hp.rope_base, 1.0f,
			       0.0f, 1.0f, 32.0f, 1.0f);
}

// QSA's selection as a mask over the n_kv cells attention reads: the indexer scores every
// block of kpool cells wholly at or before the token with a pooled key, the top qsa_budget /
// kpool blocks and the token's incomplete block stay (0), the rest is -inf. The raw keys and the
// pooled keys are kept in f16, as in llama.cpp's indexer cache.
ggml_tensor *G::qsa_mask(ggml_cgraph *gf, const LayerW &l, State &st, int il, ggml_tensor *x, ggml_tensor *pos,
		      const QsaIn &qi, int n_kv)
{
	const int D = hp.idx_dim, H = hp.idx_heads, kp = hp.kpool;
	ggml_tensor *k_raw = probe(ggml_mul_mat(ctx, l.idx_k, x), "indexer_k_raw", il);	// [D, T]
	ggml_tensor *raw = ggml_set_rows(ctx, st.idx_raw[il], k_raw, qi.k_idxs);	// reads below go through it
	ggml_build_forward_expand(gf, raw);
	ggml_tensor *pool = st.idx_pool[il];
	if (qi.n_new > 0) {	// pool the blocks this step completes: mean, norm, rope at the first member
		ggml_tensor *rows = ggml_reshape_3d(ctx, ggml_get_rows(ctx, raw, qi.new_cells), D, kp, qi.n_new);
		ggml_tensor *sum = nullptr;
		for (int i = 0; i < kp; i++) {
			ggml_tensor *slice = ggml_view_2d(ctx, rows, D, qi.n_new, rows->nb[2], i * rows->nb[1]);
			sum = sum ? ggml_add(ctx, sum, slice) : ggml_cont(ctx, slice);
		}
		ggml_tensor *pk = norm(ggml_scale(ctx, sum, 1.0f / (float)kp), l.idx_k_norm);
		pk = ggml_reshape_2d(ctx, rope(ggml_reshape_3d(ctx, pk, D, 1, qi.n_new), qi.new_pos), D, qi.n_new);
		probe(pk, "indexer_pool_k_new", il);
		pool = ggml_set_rows(ctx, pool, pk, qi.new_rows);
		ggml_build_forward_expand(gf, pool);
	}
	ggml_tensor *keys = ggml_reshape_3d(ctx, ggml_get_rows(ctx, pool, qi.pool_ids), D, 1, qi.n_pool);
	ggml_tensor *q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.idx_q, x), D, H, T);
	q = probe(rope(norm(q, l.idx_q_norm), pos), "indexer_q", il);
	ggml_tensor *w = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T), 1.0f / sqrtf((float)D));
	ggml_tensor *score = probe(ggml_lightning_indexer(ctx, q, keys, w, qi.pool_mask), "indexer_score", il);
	ggml_tensor *top = ggml_top_k(ctx, score, qi.n_top);
	ggml_tensor *keep = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n_kv), 0.0f);
	return ggml_top_k_mask(ctx, keep, top, score, qi.pool_idxs, qi.tail_idxs);	// F16 [n_kv, T]
}

// QSA (or, for a layer without an indexer, causal attention with `mask`) over n_kv cells
ggml_tensor *G::attention(ggml_cgraph *gf, const LayerW &l, State &st, int il, ggml_tensor *x, ggml_tensor *pos,
		       ggml_tensor *mask, ggml_tensor *kv_idx, int n_kv, const QsaIn &qi)
{
	const int D = hp.head_dim, H = hp.n_head, Hkv = hp.n_head_kv;
	if (hp.is_qsa(il))
		mask = qsa_mask(gf, l, st, il, x, pos, qi, n_kv);
	ggml_tensor *qg = ggml_mul_mat(ctx, l.wq, x);					// [2*D*H, T]
	const size_t es = ggml_element_size(qg);
	ggml_tensor *q = ggml_view_3d(ctx, qg, D, H, T, es * D * 2, es * D * 2 * H, 0);
	q = norm(q, l.q_norm);
	ggml_tensor *gate = ggml_cont_2d(ctx, ggml_view_3d(ctx, qg, D, H, T, es * D * 2, es * D * 2 * H, es * D), D * H, T);
	ggml_tensor *k = norm(ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.wk, x), D, Hkv, T), l.k_norm);
	ggml_tensor *v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.wv, x), D, Hkv, T);
	q = probe(rope(q, pos), "Qcur", il);
	k = probe(rope(k, pos), "Kcur", il);
	probe(v, "Vcur", il);
	ggml_tensor *kc = st.k[il], *vc = st.v[il];
	// store this step's keys and values first: the attention below reads the cache
	ggml_build_forward_expand(gf, ggml_set_rows(ctx, kc, ggml_reshape_2d(ctx, k, D * Hkv, T), kv_idx));
	ggml_build_forward_expand(gf, ggml_set_rows(ctx, vc, ggml_reshape_2d(ctx, v, D * Hkv, T), kv_idx));
	ggml_tensor *kv = ggml_permute(ctx, ggml_view_3d(ctx, kc, D, Hkv, n_kv, ggml_row_size(kc->type, D), kc->nb[1], 0),
				       0, 2, 1, 3);
	ggml_tensor *vv = ggml_permute(ctx, ggml_view_3d(ctx, vc, D, Hkv, n_kv, ggml_row_size(vc->type, D), vc->nb[1], 0),
				       0, 2, 1, 3);
	ggml_tensor *a = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), kv, vv, mask,
					     1.0f / sqrtf((float)D), 0.0f, 0.0f);
	a = probe(ggml_reshape_2d(ctx, a, D * H, T), "attn_pregate", il);
	return probe(ggml_mul_mat(ctx, l.wo, ggml_mul(ctx, a, ggml_sigmoid(ctx, gate))), "attn_output", il);
}

ggml_tensor *G::ple(const LayerW &l, State &st, ggml_tensor *emb, ggml_tensor *res, std::vector<ggml_tensor *> &stores)
{
	ggml_tensor *key = grouped_norm(ggml_mul_mat(ctx, l.ple_key, emb), l.ple_norm_key);
	ggml_tensor *value = ggml_mul_mat(ctx, l.ple_value, emb);
	ggml_tensor *query = grouped_norm(res, l.ple_norm_query);
	ggml_tensor *s = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, key, query)), 1.0f / sqrtf((float)hp.n_embd));
	return ple_rest(l, st, value, s, res, stores);
}

G::PlePart G::ple_part(const LayerW &l, ggml_tensor *emb, ggml_tensor *res, int64_t share_lo)
{
	const int hc = hp.hc;
	const int64_t n = l.ple_value->ne[1];	// the share of n_embd
	GGML_ASSERT(l.ple_key->ne[1] == n * hc && share_lo >= 0 && share_lo + n <= hp.n_embd);
	ggml_tensor *key = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.ple_key, emb), n, hc, T);
	ggml_tensor *query = grouped_norm(res, l.ple_norm_query);	// every stream whole: its norm is of the stream
	query = ggml_view_3d(ctx, query, n, hc, T, query->nb[1], query->nb[2], ggml_row_size(query->type, share_lo));
	ggml_tensor *w = ggml_reshape_2d(ctx, l.ple_norm_key, hp.n_embd, hc);
	w = ggml_cont(ctx, ggml_view_2d(ctx, w, n, hc, w->nb[1], ggml_row_size(w->type, share_lo)));
	ggml_tensor *sq = ggml_sum_rows(ctx, ggml_sqr(ctx, key));				// [1, hc, T]
	ggml_tensor *kq = ggml_sum_rows(ctx, ggml_mul(ctx, ggml_mul(ctx, key, w), query));	// [1, hc, T]
	return { ggml_mul_mat(ctx, l.ple_value, emb), ggml_reshape_2d(ctx, ggml_concat(ctx, sq, kq, 1), 2 * hc, T) };
}

ggml_tensor *G::ple_score(ggml_tensor *sums)
{
	const int hc = hp.hc;
	ggml_tensor *sq = ggml_cont(ctx, ggml_view_2d(ctx, sums, hc, T, sums->nb[1], 0));
	ggml_tensor *kq = ggml_cont(ctx, ggml_view_2d(ctx, sums, hc, T, sums->nb[1], ggml_row_size(sums->type, hc)));
	// the key's RMS norm, sqrt(mean of the squares + eps), as ggml_rms_norm's; the score's 1 / sqrt(n_embd)
	ggml_tensor *rms = ggml_sqrt(ctx, ggml_scale_bias(ctx, sq, 1.0f / (float)hp.n_embd, hp.eps));
	ggml_tensor *s = ggml_scale(ctx, ggml_div(ctx, kq, rms), 1.0f / sqrtf((float)hp.n_embd));
	return ggml_reshape_3d(ctx, s, 1, hc, T);
}

ggml_tensor *G::ple_rest(const LayerW &l, State &st, ggml_tensor *value, ggml_tensor *s, ggml_tensor *res,
			 std::vector<ggml_tensor *> &stores)
{
	const int hc = hp.hc, hc_dim = hc * hp.n_embd;
	ggml_tensor *mag = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, s), 1e-6f, INFINITY));
	ggml_tensor *gate = ggml_sigmoid(ctx, ggml_mul(ctx, ggml_sgn(ctx, s), mag));
	ggml_tensor *v3 = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, value, hp.n_embd, 1, T), hp.n_embd, hc, T, 1);
	ggml_tensor *gated = ggml_mul(ctx, v3, gate);					// [n_embd, hc, T]
	ggml_tensor *normd = ggml_reshape_3d(ctx, grouped_norm(ggml_reshape_2d(ctx, gated, hc_dim, T), l.ple_norm_conv),
					     hc_dim, T, 1);
	ggml_tensor *padded = with_history(st.ple_hist, normd, stores);	// [hist + T, hc_dim, 1]
	ggml_tensor *co = ggml_reshape_3d(ctx, ggml_silu(ctx, ple_conv(padded, l.ple_conv1d)), hp.n_embd, hc, T);
	return ggml_add(ctx, res, ggml_add(ctx, gated, co));
}

ggml_tensor *G::ple_conv(ggml_tensor *padded, ggml_tensor *w)
{
	const int64_t C = w->ne[1];
	GGML_ASSERT(w->ne[0] == hp.ple_conv_k && padded->ne[1] == C && padded->ne[0] == T + hp.ple_ngram * (hp.ple_conv_k - 1));
	ggml_tensor *args[2] = { padded, w };
	return ggml_custom_4d(ctx, GGML_TYPE_F32, C, T, 1, 1, args, 2, ple_conv_rows, GGML_N_TASKS_MAX,
			      (void *)(intptr_t)hp.ple_ngram);
}


// The output head in two (graph.h): its input, of the last position or every one, then this node's rows
ggml_tensor *head_input_graph(G &g, const Model &m, ggml_tensor *res, bool all_positions)
{
	const int T = res->ne[2];
	ggml_tensor *r = res;
	if (!all_positions && T > 1)
		r = ggml_view_3d(g.ctx, res, g.hp.n_embd, g.hp.hc, 1, res->nb[1], res->nb[2], res->nb[2] * (T - 1));
	G hg{ g.ctx, g.hp, (int)r->ne[2], g.probes };
	return g.probe(hg.hc_mix(ggml_cont(g.ctx, r), m.out_norm, m.out_down, m.out_up, false, false).cur, "result_norm");
}

ggml_tensor *head_rows_graph(G &g, const Model &m, ggml_tensor *input)
{
	return g.probe(ggml_mul_mat(g.ctx, m.output, input), "result_output");
}


// PLE n-gram rows of the T tokens just appended to st.tokens (graph.h)
void ple_rows(const Hparams &hp, const std::vector<int32_t> &toks, int T, std::vector<int32_t> &rows)
{
	const int n = hp.ple_ngram, n0 = (int)toks.size() - T;
	rows.assign((size_t)hp.ple_heads * T, 0);
	for (int i = 0; i < T; i++) {
		int64_t c[Hparams::MAX_NGRAM];		// n <= MAX_NGRAM, checked at load
		const int p = n0 + i;
		c[0] = toks[p];
		bool cut = false;
		for (int s = 1; s < n; s++) {
			int64_t t = (cut || p - s < 0) ? -1 : toks[p - s];
			cut = cut || t < 0 || t == hp.ple_eos;
			c[s] = cut ? hp.ple_eos : t;
		}
		for (int g = 2; g <= n; g++) {
			uint64_t mixed = (uint64_t)c[0] * (uint64_t)hp.ple_mult[0];
			for (int j = 1; j < g; j++)
				mixed ^= (uint64_t)c[j] * (uint64_t)hp.ple_mult[j];
			for (int h0 = 0; h0 < hp.ple_per_gram; h0++) {
				const int h = (g - 2) * hp.ple_per_gram + h0;
				rows[(size_t)i * hp.ple_heads + h] = (int32_t)(mixed % (uint64_t)hp.ple_vocab[h] + hp.ple_off[h]);
			}
		}
	}
}

// The cells attention reads: llama.cpp pads them to 256, and from 512 on a decode step splits them
// over the threads, so the count must be the same
int kv_cells(const State &st, int n_end)
{
	return std::min(st.n_ctx, std::max(256, (n_end + 255) / 256 * 256));
}

// RoPE positions of T tokens from n_past, in the 4 sections (the last one 0, as llama.cpp's text)
std::vector<int32_t> rope_positions(int n_past, int T)
{
	std::vector<int32_t> pos(4 * T);
	for (int i = 0; i < T; i++) {
		pos[0 * T + i] = pos[1 * T + i] = pos[2 * T + i] = n_past + i;
		pos[3 * T + i] = 0;
	}
	return pos;
}

// the causal mask [n_kv, T]: an attention layer without an indexer reads it
std::vector<ggml_fp16_t> causal_mask(int n_past, int T, int n_kv)
{
	std::vector<ggml_fp16_t> mask((size_t)n_kv * T);
	const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
	for (int i = 0; i < T; i++)
		for (int j = 0; j < n_kv; j++)
			mask[(size_t)i * n_kv + j] = j <= n_past + i ? zero : ninf;
	return mask;
}
