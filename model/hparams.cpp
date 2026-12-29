#include "model/hparams.h"

#include <format>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "ggml.h"
#include "model/tables.h"

namespace model {

static const char *A = "qwen4exp.";

// A number of the model's file as the int that a hyper-parameter is. One that does not fit is a file this engine
// cannot use.
static int hyper_parameter(std::string_view name, int64_t number)
{
	if (!std::in_range<int>(number))
		throw std::runtime_error(std::format("{} is {}: no size this engine can use", name, number));
	return static_cast<int>(number);
}

void Hparams::load(const GgufModel &g)
{
	auto k = [&](const char *key) { return hyper_parameter(key, g.key_i(std::string(A) + key)); };
	auto list = [&](const char *key) { return common::IndexedVector<int64_t>(g.key_arr_i(std::string(A) + key)); };
	auto unsigned_list = [&](const char *key) {
		return common::IndexedVector<uint64_t>(g.key_arr_u(std::string(A) + key));
	};
	n_layer = k("block_count");
	n_embd = k("embedding_length");
	hc = k("hyper_connection.count");
	hc_lr = k("hyper_connection.low_rank");
	n_head = k("attention.head_count");
	n_head_kv = k("attention.head_count_kv");
	head_dim = k("attention.key_length");
	n_rot = k("rope.dimension_count");
	const common::IndexedVector<int64_t> sec = list("rope.dimension_sections");
	for (int i = 0; i < 4; i++)
		sections[i] = sec.has(i) ? hyper_parameter("rope.dimension_sections", sec[i]) : 0;
	rope_base = g.key_f(std::string(A) + "rope.freq_base");
	eps = g.key_f(std::string(A) + "attention.layer_norm_rms_epsilon");
	w_scale = g.key_f(std::string(A) + "expert_weights_scale", 0);
	n_expert = k("expert_count");
	n_used = k("expert_used_count");
	shexp_ff = k("expert_shared_feed_forward_length");
	ssm_state = k("ssm.state_size");
	ssm_kheads = k("ssm.group_count");
	ssm_vheads = k("ssm.time_step_rank");
	ssm_inner = k("ssm.inner_size");
	conv_k = k("ssm.conv_kernel");
	recurrent = list("attention.recurrent_layers");  // the Gated DeltaNet layers
	ple_layers = g.key_arr_i(std::string(A) + "ple.layers");
	ple_ngram = k("ple.ngram_size");
	ple_per_gram = k("ple.heads_per_ngram");
	ple_heads = (ple_ngram - 1) * ple_per_gram;
	ple_dim = k("embedding_length_per_layer_input");
	ple_conv_k = k("ple.conv_kernel");
	ple_eos = k("ple.eos_token_id");
	ple_mult = unsigned_list("ple.layer_multipliers");
	ple_off = unsigned_list("ple.head_offsets");
	ple_vocab = unsigned_list("ple.head_vocab_sizes");
	n_vocab = hyper_parameter("the vocabulary", g.index.get(head_rows_name).meta->ne[1]);
	qsa_budget = k("attention.indexer.top_k");
	idx_heads = k("attention.indexer.head_count");
	idx_dim = k("attention.indexer.key_length");
	compress = list("attention.compress_ratios");
	kpool = 0;
	for (int64_t r : compress)
		if (r > 0) {
			if (kpool && r != kpool)
				throw std::runtime_error(std::format(
					"QSA layers with block sizes {} and {}: llama.cpp needs one", kpool, r));
			kpool = hyper_parameter("attention.compress_ratios", r);
		}

	// what this engine implements; anything else would compute something different without notice
	for (const auto &[name, info] : g.index.tensors)
		if (!find_tensor(name))
			throw std::runtime_error(std::format("{}: a tensor that this engine does not know", name));
	if (recurrent.size() != n_layer)
		throw std::runtime_error(
			std::format("recurrent_layers has {} entries for {} layers", recurrent.size(), n_layer));
	if (ple_ngram < 2 || ple_ngram > max_ngram)
		throw std::runtime_error(
			std::format("PLE n-gram size {}, this engine supports 2 to {}", ple_ngram, max_ngram));
	if (ple_mult.size() < ple_ngram || ple_off.size() != ple_heads || ple_vocab.size() != ple_heads)
		throw std::runtime_error(std::format(
			"PLE arrays ({} multipliers, {} offsets, {} vocab sizes) do not fit {} heads of {}-grams",
			ple_mult.size(), ple_off.size(), ple_vocab.size(), ple_heads, ple_ngram));
	// A head's rows are rows of the PLE table, which an int counts (ple_rows). In a file without the table nothing
	// reads a head.
	if (const TensorInfo *table = g.index.find(table_names[tab_ple])) {
		const int rows = hyper_parameter("the PLE table's rows", table->meta->ne[1]);
		for (int head = 0; head < ple_heads; head++) {
			const uint64_t vocab = ple_vocab[head], offset = ple_off[head];
			if (vocab == 0 || std::cmp_greater(vocab, rows) || offset > static_cast<uint64_t>(rows) - vocab)
				throw std::runtime_error(
					std::format("PLE head {}: {} rows from row {} on, in a table of {}", head,
						vocab, offset, rows));
		}
	}
	if (ple_layers.size() > 1)  // a KvCache keeps one PLE history (ple_hist)
		throw std::runtime_error(std::format("{} PLE layers: this engine implements one", ple_layers.size()));
	for (int64_t l : ple_layers)
		if (l < 0 || l >= n_layer)
			throw std::runtime_error(std::format("PLE layer {} of {} layers", l, n_layer));
	for (const char *key : { "rope.scaling.type", "rope.scaling.factor", "rope.scaling.original_context_length" })
		if (g.has_key(std::string(A) + key))
			throw std::runtime_error(
				std::format("{}{} is set: this engine implements RoPE without scaling", A, key));
	if (qsa_budget <= 0)
		throw std::runtime_error(std::format("attention.indexer.top_k is {}", qsa_budget));
	if (compress.size() != n_layer || kpool < 2 || qsa_budget % kpool || idx_heads <= 0 || idx_dim <= 0)
		throw std::runtime_error(std::format(
			"QSA: {} compress ratios for {} layers, block size {}, budget {}, {} indexer heads of {}",
			compress.size(), n_layer, kpool, qsa_budget, idx_heads, idx_dim));
	if (hc_lr <= 0 || int64_t{ n_embd } * hc != g.index.get(head_mix_norm_name).meta->ne[0])
		throw std::runtime_error("hyper-connection sizes do not match the output mixer");
}

bool UnsplitHparams::is_ple(int il) const
{
	for (int64_t l : ple_layers)
		if (l == il)
			return true;
	return false;
}

bool UnsplitHparams::has(int il, TensorLayers layers) const
{
	switch (layers) {
	case TensorLayers::all:
		return true;
	case TensorLayers::deltanet:
		return is_recurrent(il);
	case TensorLayers::attention:
		return !is_recurrent(il);
	case TensorLayers::indexed:
		return is_qsa(il);
	case TensorLayers::ple:
		return is_ple(il);
	}
	return false;
}

bool Hparams::can_split(int P) const
{
	return P >= 1 && ssm_kheads % P == 0 && ssm_vheads % ssm_kheads == 0 && n_head % P == 0 &&
		(P == 1 || P >= n_head_kv) && n_expert % P == 0 && shexp_ff % P == 0 && (shexp_ff / P) % 32 == 0 &&
		n_embd % P == 0 && (n_embd / P) % 32 == 0;
}

ShardHparams Hparams::share(int P) const
{
	if (!can_split(P))
		throw std::runtime_error(
			std::format("split over {} nodes: needs a divisor of {} key heads, {} query heads, {} experts, "
				    "{}/32 inner rows of the shared expert and {}/32 of n_embd, at least {}",
				P, ssm_kheads, n_head, n_expert, shexp_ff, n_embd, n_head_kv));
	ShardHparams h;
	// NOLINTNEXTLINE(cppcoreguidelines-slicing): the unsplit part is what is meant
	static_cast<UnsplitHparams &>(h) = *this;
	h.ssm_kheads = ssm_kheads / P;
	h.ssm_vheads = ssm_vheads / P;
	h.n_head = n_head / P;
	h.n_head_kv = P > 1 ? 1 : n_head_kv;
	return h;
}

}  // namespace model
