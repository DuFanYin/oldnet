// Tests of the PLE layer's convolution as one op (model/step/graph.h) against llama.cpp's.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <sys/wait.h>
#include <tuple>
#include <unistd.h>
#include <vector>

#include "device/clock.h"
#include "ggml-cpu.h"
#include "model/costs/layer_costs.h"
#include "model/run/graph_cache.h"
#include "model/run/pad.h"
#include "model/run/runner.h"
#include "model/step/graph.h"
#include "model/step/inputs.h"
#include "model/step/stage_plan.h"
#include "model/tables.h"
#include "tests/model/harness.h"

using namespace model;

// The PLE layer's convolution as one op (ModelOps::ple_conv) gives the bits of what llama.cpp computes it as, im2col
// then a BF16 product (the graph it replaced): on values of every size and sign, some that BF16 rounds to even, some
// subnormal, channel counts no thread count divides, a decode step's T, a chunk's, one of more channels than the op
// takes at once and one whose channel's inputs are more than it takes at once (conv_tile), on 1 and 4 threads
TEST(ple_conv)
{
	Hparams hp{};
	hp.ple_ngram = 3;
	hp.ple_conv_k = 4;
	const int K = hp.ple_conv_k, d = hp.ple_ngram;
	uint64_t seed = 12345;
	auto rnd = [&] {  // in [0, 1)
		seed = seed * 6364136223846793005ull + 1442695040888963407ull;
		return (double)(seed >> 11) / (double)(1ull << 53);
	};
	for (const int token_count : { 1, 8, 16, 300, 4200 })
		for (const int C : { 1, 7, 1003 })
			for (const int threads : { 1, 4 }) {
				if ((int64_t)token_count * C > 400000)
					continue;
				const int L = token_count + d * (K - 1);
				ggml_init_params ip = { 64 << 20, nullptr, false };
				ggml_context *ctx = ggml_init(ip);
				ggml_tensor *padded = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, L, C, 1);
				ggml_tensor *w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, C);
				float *xp = (float *)padded->data;
				for (int i = 0; i < L * C; i++) {
					const double u = rnd();
					float v = (float)((rnd() - 0.5) * pow(10.0, 8 * u - 4));
					if (i % 97 == 5)
						v = 1e-40f * (float)(rnd() - 0.5);  // subnormal
					else if (i % 89 ==
						7) {  // halfway between two BF16 values, of v's size (a product of
						uint32_t b;  // any size could overflow a float, which no step's values
							     // do)
						memcpy(&b, &v, 4);
						b = (b & 0xffff0000u) | 0x8000u;
						memcpy(&v, &b, 4);
					}
					xp[i] = v;
				}
				ggml_bf16_t *wp = (ggml_bf16_t *)w->data;
				for (int i = 0; i < K * C; i++)
					wp[i] = ggml_fp32_to_bf16((float)((rnd() - 0.5) * 4));
				// llama.cpp's
				ggml_tensor *p2 = ggml_reshape_3d(ctx, padded, L, 1, C);
				ggml_tensor *kshape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
				ggml_tensor *im = ggml_im2col(ctx, kshape, p2, 1, 0, 0, 0, d, 0, false, GGML_TYPE_F32);
				ggml_tensor *xi = ggml_reshape_4d(ctx, im, K, token_count, C, 1);
				ggml_tensor *y = ggml_mul_mat(ctx, ggml_reshape_3d(ctx, w, K, 1, C), xi);
				y = ggml_cont(ctx, ggml_permute(ctx, y, 2, 1, 0, 3));
				// the op
				ModelOps g{ ctx, hp, token_count, nullptr };
				ggml_tensor *z = g.ple_conv(padded, w);
				ggml_cgraph *gf = ggml_new_graph(ctx);
				ggml_build_forward_expand(gf, y);
				ggml_build_forward_expand(gf, z);
				CHECK(ggml_graph_compute_with_ctx(ctx, gf, threads) == GGML_STATUS_SUCCESS);
				CHECK(ggml_nelements(y) == (int64_t)C * token_count &&
					ggml_nelements(z) == (int64_t)C * token_count);
				CHECK(memcmp(y->data, z->data, ggml_nbytes(z)) == 0);
				// and the op is the sum it says, near enough
				for (int c = 0; c < C; c += 101)
					for (int t = 0; t < token_count; t++) {
						double s = 0, a = 0;
						for (int k = 0; k < K; k++) {
							const double p = (double)ggml_bf16_to_fp32(wp[c * K + k]) *
								xp[c * L + t + k * d];
							s += p;
							a += fabs(p);
						}
						CHECK(fabs(((float *)z->data)[t * C + c] - s) <= 0.01 * a + 1e-30);
					}
				ggml_free(ctx);
			}
}
