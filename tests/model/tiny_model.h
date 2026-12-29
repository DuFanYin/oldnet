// A made-up model small enough to be written here and computed in milliseconds.
#pragma once
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <format>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "common/numbers.h"
#include "ggml.h"
#include "gguf.h"
#include "model/tensor_data.h"
#include "tests/check.h"

// a model file of three layers, all Gated DeltaNets, its weights small and pseudo-random: gone with this
struct TinyModel {
	std::string path;
	static constexpr int64_t E = 64, hc = 2, lr = 16, S = 32, Hk = 2, Hv = 4, experts = 4, vocab = 64;

	// one_more: a tensor besides the model's, if a name is given. more_keys: puts keys of its own in the file, or
	// other values under the model's.
	explicit TinyModel(const std::string &one_more = "", const std::function<void(gguf_context *)> &more_keys = {})
	{
		char name[] = "/tmp/tiny-model-XXXXXX";
		const int fd = mkstemp(name);
		CHECK(fd >= 0);
		close(fd);
		path = name;
		gguf_context *g = gguf_init_empty();
		gguf_set_val_str(g, "general.architecture", "qwen4exp");
		const std::map<std::string, uint32_t> ints = { { "block_count", 3 }, { "embedding_length", E },
			{ "hyper_connection.count", hc }, { "hyper_connection.low_rank", lr },
			{ "attention.head_count", 2 }, { "attention.head_count_kv", 1 }, { "attention.key_length", 32 },
			{ "rope.dimension_count", 16 }, { "expert_count", experts }, { "expert_used_count", 2 },
			{ "expert_shared_feed_forward_length", 64 }, { "ssm.state_size", S }, { "ssm.group_count", Hk },
			{ "ssm.time_step_rank", Hv }, { "ssm.inner_size", S * Hv }, { "ssm.conv_kernel", 4 },
			{ "ple.ngram_size", 2 }, { "ple.heads_per_ngram", 1 },
			{ "embedding_length_per_layer_input", 32 }, { "ple.conv_kernel", 4 }, { "ple.eos_token_id", 0 },
			{ "attention.indexer.top_k", 4 }, { "attention.indexer.head_count", 1 },
			{ "attention.indexer.key_length", 32 } };
		for (const auto &[k, v] : ints)
			gguf_set_val_u32(g, ("qwen4exp." + k).c_str(), v);
		gguf_set_val_f32(g, "qwen4exp.rope.freq_base", 10000);
		gguf_set_val_f32(g, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
		const std::map<std::string, std::vector<int32_t>> arrays = {
			{ "rope.dimension_sections", { 4, 2, 2, 0 } }, { "attention.recurrent_layers", { 1, 1, 1 } },
			{ "attention.compress_ratios", { 0, 0, 4 } }, { "ple.layer_multipliers", { 1, 1 } },
			{ "ple.head_offsets", { 0 } }, { "ple.head_vocab_sizes", { vocab } }
		};
		for (const auto &[k, v] : arrays)
			gguf_set_arr_data(g, ("qwen4exp." + k).c_str(), GGUF_TYPE_INT32, v.data(), v.size());
		if (more_keys)
			more_keys(g);
		ggml_context *ctx = ggml_init({ 16 << 20, nullptr, false });
		uint32_t x = 12345;
		auto add = [&](const std::string &n, std::vector<int64_t> ne) {
			ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, common::narrow<int>(ne.size()), ne.data());
			for (int64_t i = 0; i < ggml_nelements(t); i++) {
				x = x * 1664525u + 1013904223u;
				model::data_at<float>(t)[i] = (static_cast<float>(x >> 8) / 16777216.0f - 0.4f) * 0.2f;
			}
			ggml_set_name(t, n.c_str());
			gguf_add_tensor(g, t);
		};
		add("token_embd.weight", { E, vocab });
		add("output.weight", { E, vocab });
		add("output_hc_norm.weight", { E * hc });
		add("output_hc_down.weight", { E * hc, lr });
		add("output_hc_up.weight", { lr, E * hc });
		for (int il = 0; il < 3; il++) {
			const std::string b = std::format("blk.{}.", il);
			for (const char *mix : { "attn", "ffn" }) {
				add(std::format("{}hc_{}_norm.weight", b, mix), { E * hc });
				add(std::format("{}hc_{}_down_inject.weight", b, mix), { E * hc, lr + hc });
				add(std::format("{}hc_{}_up.weight", b, mix), { lr, E * hc });
			}
			add(b + "attn_qkv_gate.weight", { E, 2 * S * Hk + 2 * S * Hv });
			add(b + "ssm_beta_alpha.weight", { E, 2 * Hv });
			add(b + "ssm_a", { Hv });
			add(b + "ssm_dt.bias", { Hv });
			add(b + "ssm_conv1d.weight", { 4, 2 * S * Hk + S * Hv });
			add(b + "ssm_norm.weight", { S });
			add(b + "ssm_out.weight", { S * Hv, E });
			add(b + "ffn_gate_inp.weight", { E, experts });
			for (const char *p : { "up", "gate", "down" }) {
				add(std::format("{}ffn_{}_exps.weight", b, p), { E, 64, experts });
				add(std::format("{}ffn_{}_shexp.weight", b, p), { E, 64 });
			}
			add(b + "ffn_gate_inp_shexp.weight", { E });
		}
		// No layer here reads the n-gram table, but a node looks for it in every model file.
		add("per_layer_token_embd.weight", { 32, vocab });
		if (!one_more.empty())
			add(one_more, { E });
		const bool written = gguf_write_to_file(g, path.c_str(), false);
		ggml_free(ctx);
		gguf_free(g);
		CHECK(written);
	}
	~TinyModel() { unlink(path.c_str()); }
	TinyModel(const TinyModel &) = delete;
	TinyModel &operator=(const TinyModel &) = delete;
};
