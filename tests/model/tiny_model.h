// Made-up models small enough to be written here and computed in milliseconds.
#pragma once
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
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
		ggml_context *ctx = ggml_init({ .mem_size = 16 << 20, .mem_buffer = nullptr, .no_alloc = false });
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

// The tiny model's weights in six layers of the kinds of the real one's: layer 1 reads the n-gram table, layer 3 is an
// attention layer with an indexer, the others are Gated DeltaNets. Two layers a stage: a stage of each kind.
struct TinyModelOfAllKinds {
	std::string path;
	static constexpr int layer_count = 6, ple_layer = 1, attention_layer = 3;

	TinyModelOfAllKinds()
	{
		const TinyModel tiny;
		ggml_context *source = nullptr;
		gguf_context *from = gguf_init_from_file(tiny.path.c_str(), { .no_alloc = false, .ctx = &source });
		CHECK(from && source);
		gguf_context *to = gguf_init_empty();
		gguf_set_kv(to, from);
		gguf_set_val_u32(to, "qwen4exp.block_count", layer_count);
		const int32_t recurrent[] = { 1, 1, 1, 0, 1, 1 }, block_sizes[] = { 0, 0, 0, 4, 0, 0 },
			      ple_layers[] = { ple_layer };
		gguf_set_arr_data(to, "qwen4exp.attention.recurrent_layers", GGUF_TYPE_INT32, recurrent, layer_count);
		gguf_set_arr_data(to, "qwen4exp.attention.compress_ratios", GGUF_TYPE_INT32, block_sizes, layer_count);
		gguf_set_arr_data(to, "qwen4exp.ple.layers", GGUF_TYPE_INT32, ple_layers, 1);
		ggml_context *made = ggml_init({ .mem_size = 16 << 20, .mem_buffer = nullptr, .no_alloc = false });
		auto add_copy = [&](const ggml_tensor *t, const std::string &name) {
			ggml_tensor *copy = ggml_dup_tensor(made, t);
			memcpy(copy->data, t->data, ggml_nbytes(t));
			ggml_set_name(copy, name.c_str());
			gguf_add_tensor(to, copy);
		};
		for (int64_t i = 0; i < gguf_get_n_tensors(from); i++) {
			const std::string name = gguf_get_tensor_name(from, i);
			const ggml_tensor *t = ggml_get_tensor(source, name.c_str());
			if (!name.starts_with("blk."))
				add_copy(t, name);
			for (int layer = 0; layer < layer_count; layer++) {
				const std::string prefix = std::format("blk.{}.", layer % 3);
				if (!name.starts_with(prefix))
					continue;
				const std::string suffix = name.substr(prefix.size());
				const bool is_deltanet =
					suffix.starts_with("attn_qkv_gate") || suffix.starts_with("ssm_");
				if (layer != attention_layer || !is_deltanet)
					add_copy(t, std::format("blk.{}.{}", layer, suffix));
			}
		}
		constexpr int64_t E = TinyModel::E, streams = E * TinyModel::hc, D = 32, H = 2;
		uint32_t x = 54321;
		auto add = [&](int layer, const char *suffix, std::vector<int64_t> ne, ggml_type type = GGML_TYPE_F32) {
			ggml_tensor *t = ggml_new_tensor(made, type, common::narrow<int>(ne.size()), ne.data());
			std::vector<float> values(common::narrow<size_t>(ggml_nelements(t)));
			for (float &value : values) {
				x = x * 1664525u + 1013904223u;
				value = (static_cast<float>(x >> 8) / 16777216.0f - 0.4f) * 0.5f;
			}
			if (type == GGML_TYPE_BF16)
				ggml_fp32_to_bf16_row(values.data(), model::data_at<ggml_bf16_t>(t), ggml_nelements(t));
			else
				memcpy(t->data, values.data(), ggml_nbytes(t));
			ggml_set_name(t, std::format("blk.{}.{}.weight", layer, suffix).c_str());
			gguf_add_tensor(to, t);
		};
		add(attention_layer, "attn_q", { E, 2 * D * H });
		add(attention_layer, "attn_k", { E, D });
		add(attention_layer, "attn_v", { E, D });
		add(attention_layer, "attn_output", { D * H, E });
		for (const char *of_one_head : { "attn_q_norm", "attn_k_norm", "indexer.q_norm", "indexer.k_norm" })
			add(attention_layer, of_one_head, { D });
		add(attention_layer, "indexer.q_proj", { E, D });
		add(attention_layer, "indexer.k_proj", { E, D });
		add(ple_layer, "ple_key", { 32, streams });
		add(ple_layer, "ple_value", { 32, E });
		for (const char *norm : { "ple_norm_key", "ple_norm_query", "ple_norm_conv" })
			add(ple_layer, norm, { streams });
		add(ple_layer, "ple_conv1d", { 4, streams }, GGML_TYPE_BF16);
		char name[] = "/tmp/tiny-model-XXXXXX";
		const int fd = mkstemp(name);
		CHECK(fd >= 0);
		close(fd);
		path = name;
		const bool written = gguf_write_to_file(to, path.c_str(), false);
		ggml_free(made);
		gguf_free(to);
		ggml_free(source);
		gguf_free(from);
		CHECK(written);
	}
	~TinyModelOfAllKinds() { unlink(path.c_str()); }
	TinyModelOfAllKinds(const TinyModelOfAllKinds &) = delete;
	TinyModelOfAllKinds &operator=(const TinyModelOfAllKinds &) = delete;
};
