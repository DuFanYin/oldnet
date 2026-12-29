#include "model/step/unfused_kernels.h"

#include <algorithm>
#include <cstdint>

#include "ggml-cpu.h"
#include "model/tensor_data.h"

namespace model {

// ggml's DSV4_HC_POST on the CPU: the same arithmetic for each element in the same order, but row by row, which saves a
// 64-bit division and remainder per element.
// dst [n_embd, hc, T] = x [n_embd, T] * post [hc, T] + residual [n_embd, hc, T], stream by stream. The product and the
// sum are rounded each (no fused multiply-add), as ggml's are.
void hc_post_rows(ggml_tensor *dst, int ith, int nth, void *)
{
	const ggml_tensor *x = dst->src[0], *res = dst->src[1], *post = dst->src[2];
	GGML_ASSERT(x->nb[0] == sizeof(float) && res->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
	const int64_t E = x->ne[0], hc = res->ne[1], T = x->ne[1], rows = hc * T;
	for (int64_t r = rows * ith / nth; r < rows * (ith + 1) / nth; r++) {
		const size_t ih = static_cast<size_t>(r % hc), it = static_cast<size_t>(r / hc);
		const float *xr = data_at<const float>(x, it * x->nb[1]);
		const float *rr = data_at<const float>(res, ih * res->nb[1] + it * res->nb[2]);
		float *d = data_at<float>(dst, ih * dst->nb[1] + it * dst->nb[2]);
		const float pv = *data_at<const float>(post, ih * post->nb[0] + it * post->nb[1]);
		for (int64_t i0 = 0; i0 < E; i0++) {
			float sum = xr[i0] * pv;
			sum += rr[i0];
			d[i0] = sum;
		}
	}
}

// The PLE layer's convolution (ModelOps::ple_conv): dst[c, t] = sum over k < K of w[k, c] x[t + k d, c], of x [L, C] (a
// row is a channel's history and its T new values, L = T + d (K - 1), which gives the dilation d) and the kernel w
// [K, C] (BF16). The bits are llama.cpp's: each input is made BF16, and each product is made in float and summed in
// double from 0 in k's order, as ggml_vec_dot_bf16 does at K < 32. Inputs are converted conv_tile at a time, on the
// stack.
constexpr int64_t conv_tile = 4096;
void ple_conv_rows(ggml_tensor *dst, int ith, int nth, void *)
{
	const ggml_tensor *x = dst->src[0], *w = dst->src[1];
	const int64_t K = w->ne[0], C = w->ne[1], T = dst->ne[1], L = x->ne[0];
	const int64_t d = K > 1 ? (L - T) / (K - 1) : 0;
	const int64_t span = d * (K - 1);  // the inputs an output reaches beyond its own position
	GGML_ASSERT(x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32);
	GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(w) && ggml_is_contiguous(dst));
	GGML_ASSERT(x->ne[1] == C && dst->ne[0] == C && L == T + span && K <= 16 && span < conv_tile);
	const int64_t c0 = C * ith / nth, c1 = C * (ith + 1) / nth;
	const bool rows = L <= conv_tile;                                     // whole rows at a time
	const int64_t g = rows ? std::min(conv_tile / L, conv_tile / K) : 1;  // channels at a time
	const int64_t tile = rows ? T : conv_tile - span;                     // a channel's outputs at a time
	const auto to_bf16 = ggml_get_type_traits_cpu(GGML_TYPE_BF16)->from_float;
	ggml_bf16_t xb[conv_tile];
	float xf[conv_tile], wf[conv_tile];
	float *out = data_at<float>(dst);
	for (int64_t cg = c0; cg < c1; cg += g) {
		const int64_t ng = std::min(g, c1 - cg);
		ggml_cpu_bf16_to_fp32(data_at<const ggml_bf16_t>(w) + cg * K, wf, ng * K);
		for (int64_t t0 = 0; t0 < T; t0 += tile) {
			const int64_t n = std::min(tile, T - t0), len = (ng - 1) * L + n + span;  // (ng > 1: t0 0, n T)
			to_bf16(data_at<const float>(x) + cg * L + t0, xb, len);
			ggml_cpu_bf16_to_fp32(xb, xf, len);
			for (int64_t c = cg; c < cg + ng; c++) {
				const float *xr = xf + (c - cg) * L, *wr = wf + (c - cg) * K;
				for (int64_t t = 0; t < n; t++) {
					double sum = 0;
					for (int64_t k = 0; k < K; k++) {
						const float p = wr[k] * xr[t + k * d];
						sum += static_cast<double>(p);
					}
					out[(t0 + t) * C + c] = static_cast<float>(sum);
				}
			}
		}
	}
}

}  // namespace model
