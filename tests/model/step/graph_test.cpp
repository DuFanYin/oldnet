// Tests of the PLE layer's convolution as one op (model/step/graph.h) against llama.cpp's.
#include "model/step/graph.h"

#include <cmath>
#include <cstdint>
#include <cstring>

#include "common/numbers.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "model/hparams.h"
#include "model/tensor_data.h"
#include "tests/check.h"

using namespace model;

// The PLE layer's convolution is one op here, where llama.cpp makes it of im2col and a BF16 product. The values are of
// every size and sign, some halfway between two BF16 values, some subnormal. The sizes are those of a decode step and a
// chunk, one that no number of threads divides, and two that are more than the op takes at once.
TEST(model_ops_ple_conv_gives_the_bits_of_llama_cpps)
{
	ShardHparams hp{};
	hp.ple_ngram = 3;
	hp.ple_conv_k = 4;
	const int kernel_size = hp.ple_conv_k, dilation = hp.ple_ngram;
	uint64_t seed = 12345;
	auto random = [&] {  // in [0, 1)
		seed = seed * 6364136223846793005ull + 1442695040888963407ull;
		return common::ratio(seed >> 11, 1ull << 53);
	};
	for (const int token_count : { 1, 8, 16, 300, 4200 })
		for (const int channels : { 1, 7, 1003 })
			for (const int threads : { 1, 4 }) {
				const int64_t output_count = int64_t{ channels } * token_count;
				if (output_count > 400000)
					continue;
				const int padded_count = token_count + dilation * (kernel_size - 1);
				ggml_init_params params = {
					.mem_size = 64 << 20, .mem_buffer = nullptr, .no_alloc = false
				};
				ggml_context *context = ggml_init(params);
				ggml_tensor *padded =
					ggml_new_tensor_3d(context, GGML_TYPE_F32, padded_count, channels, 1);
				ggml_tensor *weights =
					ggml_new_tensor_2d(context, GGML_TYPE_BF16, kernel_size, channels);
				float *padded_values = data_at<float>(padded);
				for (int i = 0; i < padded_count * channels; i++) {
					const double size = random();
					float value = static_cast<float>((random() - 0.5) * pow(10.0, 8 * size - 4));
					if (i % 97 == 5)
						value = 1e-40f * static_cast<float>(random() - 0.5);  // subnormal
					else if (i % 89 == 7) {
						// Halfway between two BF16 values near it, so that no product
						// overflows.
						uint32_t bits;
						memcpy(&bits, &value, 4);
						bits = (bits & 0xffff0000u) | 0x8000u;
						memcpy(&value, &bits, 4);
					}
					padded_values[i] = value;
				}
				ggml_bf16_t *weight_values = data_at<ggml_bf16_t>(weights);
				for (int i = 0; i < kernel_size * channels; i++)
					weight_values[i] = ggml_fp32_to_bf16(static_cast<float>((random() - 0.5) * 4));
				// As llama.cpp makes it.
				ggml_tensor *input = ggml_reshape_3d(context, padded, padded_count, 1, channels);
				ggml_tensor *kernel_shape = ggml_new_tensor_2d(context, GGML_TYPE_F32, kernel_size, 1);
				ggml_tensor *columns = ggml_im2col(
					context, kernel_shape, input, 1, 0, 0, 0, dilation, 0, false, GGML_TYPE_F32);
				ggml_tensor *column_matrices =
					ggml_reshape_4d(context, columns, kernel_size, token_count, channels, 1);
				ggml_tensor *expected = ggml_mul_mat(context,
					ggml_reshape_3d(context, weights, kernel_size, 1, channels), column_matrices);
				expected = ggml_cont(context, ggml_permute(context, expected, 2, 1, 0, 3));
				ModelOps ops{ context, hp, token_count, nullptr };
				ggml_tensor *convolved = ops.ple_conv(padded, weights);
				ggml_cgraph *graph = ggml_new_graph(context);
				ggml_build_forward_expand(graph, expected);
				ggml_build_forward_expand(graph, convolved);
				CHECK(ggml_graph_compute_with_ctx(context, graph, threads) == GGML_STATUS_SUCCESS);
				CHECK(ggml_nelements(expected) == output_count &&
					ggml_nelements(convolved) == output_count);
				CHECK(memcmp(expected->data, convolved->data, ggml_nbytes(convolved)) == 0);
				// And it is the convolution, near enough.
				const float *convolved_values = data_at<const float>(convolved);
				for (int c = 0; c < channels; c += 101)
					for (int t = 0; t < token_count; t++) {
						double sum = 0, magnitude = 0;
						for (int k = 0; k < kernel_size; k++) {
							const double term =
								static_cast<double>(ggml_bf16_to_fp32(
									weight_values[c * kernel_size + k])) *
								static_cast<double>(padded_values[c * padded_count + t +
									k * dilation]);
							sum += term;
							magnitude += fabs(term);
						}
						const double convolved_value =
							static_cast<double>(convolved_values[t * channels + c]);
						CHECK(fabs(convolved_value - sum) <= 0.01 * magnitude + 1e-30);
					}
				ggml_free(context);
			}
}
