#include "model/model.h"

#include <malloc.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

#include "base/util.h"

static const char *A = "qwen4exp.";

void Hparams::load(const GgufModel &g)
{
	auto k = [&](const char *key) { return g.key_i(std::string(A) + key); };
	n_layer = k("block_count");
	n_embd = k("embedding_length");
	hc = k("hyper_connection.count");
	hc_lr = k("hyper_connection.low_rank");
	n_head = k("attention.head_count");
	n_head_kv = k("attention.head_count_kv");
	head_dim = k("attention.key_length");
	n_rot = k("rope.dimension_count");
	std::vector<int64_t> sec = g.key_arr_i(std::string(A) + "rope.dimension_sections");
	for (int i = 0; i < 4; i++)
		sections[i] = i < (int)sec.size() ? sec[i] : 0;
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
	// recurrent (Gated DeltaNet) layers listed, or as llama.cpp derives them: every layer but each
	// full_attention_interval-th (Qwen3.8-Flash-Next's GGUF has only the interval)
	if (g.has_key(std::string(A) + "attention.recurrent_layers")) {
		recurrent = g.key_arr_i(std::string(A) + "attention.recurrent_layers");
	} else {
		const int every = k("full_attention_interval");
		if (every <= 0)
			die("full_attention_interval %d", every);
		for (int il = 0; il < n_layer; il++)
			recurrent.push_back((il + 1) % every != 0);
	}
	ple_layers = g.key_arr_i(std::string(A) + "ple.layers");
	ple_ngram = k("ple.ngram_size");
	ple_per_gram = k("ple.heads_per_ngram");
	ple_heads = (ple_ngram - 1) * ple_per_gram;
	ple_dim = k("embedding_length_per_layer_input");
	ple_conv_k = k("ple.conv_kernel");
	ple_eos = k("ple.eos_token_id");
	ple_mult = g.key_arr_i(std::string(A) + "ple.layer_multipliers");
	ple_off = g.key_arr_i(std::string(A) + "ple.head_offsets");
	ple_vocab = g.key_arr_i(std::string(A) + "ple.head_vocab_sizes");
	n_vocab = g.get("output.weight").meta->ne[1];
	qsa_budget = k("attention.indexer.top_k");
	idx_heads = k("attention.indexer.head_count");
	idx_dim = k("attention.indexer.key_length");
	compress = g.key_arr_i(std::string(A) + "attention.compress_ratios");
	kpool = 0;
	for (int64_t r : compress)
		if (r > 0) {
			if (kpool && r != kpool)
				die("QSA layers with block sizes %d and %lld: llama.cpp needs one", kpool, (long long)r);
			kpool = (int)r;
		}

	// what this engine implements; anything else would compute something different without notice
	if ((int)recurrent.size() != n_layer)
		die("recurrent_layers has %zu entries for %d layers", recurrent.size(), n_layer);
	if (ple_ngram < 2 || ple_ngram > MAX_NGRAM)
		die("PLE n-gram size %d, this engine supports 2 to %d", ple_ngram, MAX_NGRAM);
	if ((int)ple_mult.size() < ple_ngram || (int)ple_off.size() != ple_heads || (int)ple_vocab.size() != ple_heads)
		die("PLE arrays (%zu multipliers, %zu offsets, %zu vocab sizes) do not fit %d heads of %d-grams", ple_mult.size(),
		    ple_off.size(), ple_vocab.size(), ple_heads, ple_ngram);
	if (ple_layers.size() > 1)		// a State keeps one PLE history (ple_hist)
		die("%zu PLE layers: this engine implements one", ple_layers.size());
	for (int64_t l : ple_layers)
		if (l < 0 || l >= n_layer)
			die("PLE layer %lld of %d layers", (long long)l, n_layer);
	for (const char *key : { "rope.scaling.type", "rope.scaling.factor", "rope.scaling.original_context_length" })
		if (g.has_key(std::string(A) + key))
			die("%s%s is set: this engine implements RoPE without scaling", A, key);
	if (qsa_budget <= 0)
		die("attention.indexer.top_k is %d", qsa_budget);
	if ((int)compress.size() != n_layer || kpool < 2 || qsa_budget % kpool || idx_heads <= 0 || idx_dim <= 0)
		die("QSA: %zu compress ratios for %d layers, block size %d, budget %d, %d indexer heads of %d", compress.size(),
		    n_layer, kpool, qsa_budget, idx_heads, idx_dim);
	if (hc_lr <= 0 || n_embd * hc != (int)g.get("output_hc_norm.weight").meta->ne[0])
		die("hyper-connection sizes do not match the output mixer");
}

bool Hparams::is_ple(int il) const
{
	for (int64_t l : ple_layers)
		if (l == il)
			return true;
	return false;
}

// The rank-th of P nodes' share of a layer tensor (docs/compute.md, Split layers): Gated
// DeltaNet by key heads (with the value heads that use them: value head h uses key head h mod Hk),
// QSA by query heads (with the one KV head they share), routed experts by id, the shared expert by
// its inner dimension. The rest (mixing, router, norms, indexer, PLE) every node holds whole.
Cut split_cut(const Hparams &hp, const std::string &name, int P, int r)
{
	Cut c;
	const size_t dot = name.find('.', 4);
	if (P == 1 || name.rfind("blk.", 0) != 0 || dot == std::string::npos)
		return c;
	const std::string n = name.substr(dot + 1);
	const int64_t S = hp.ssm_state, Hk = hp.ssm_kheads, Hv = hp.ssm_vheads, nk = Hk / P, a = r * nk;
	auto heads = [&](int64_t base, int64_t unit, bool values) {	// key heads [a, a + nk), or the value heads of them
		for (int64_t j = 0; j < (values ? Hv / Hk : 1); j++)
			c.segs.push_back({ base + unit * (a + j * Hk), base + unit * (a + nk + j * Hk) });
	};
	const int64_t D = hp.head_dim, nq = hp.n_head / P, aq = r * nq, g = aq / (hp.n_head / hp.n_head_kv);
	const int64_t ne = hp.n_expert / P, nf = hp.shexp_ff / P;
	if (n == "attn_qkv_gate.weight" || n == "ssm_conv1d.weight") {	// rows: q, k, v (and z) per head
		c.dim = 1;
		heads(0, S, false);
		heads(S * Hk, S, false);
		heads(2 * S * Hk, S, true);
		if (n == "attn_qkv_gate.weight")
			heads(2 * S * Hk + S * Hv, S, true);
	} else if (n == "ssm_beta_alpha.weight") {	// rows: beta, alpha per value head
		c.dim = 1;
		heads(0, 1, true);
		heads(Hv, 1, true);
	} else if (n == "ssm_a" || n == "ssm_dt.bias") {
		c.dim = 0;
		heads(0, 1, true);
	} else if (n == "ssm_out.weight") {		// inputs: S per value head
		c.dim = 0;
		heads(0, S, true);
	} else if (n == "attn_q.weight")		// rows: q and gate of every query head
		c = { 1, { { 2 * D * aq, 2 * D * (aq + nq) } } };
	else if (n == "attn_k.weight" || n == "attn_v.weight")
		c = { 1, { { D * g, D * (g + 1) } } };
	else if (n == "attn_output.weight")
		c = { 0, { { D * aq, D * (aq + nq) } } };
	else if (n == "ffn_up_exps.weight" || n == "ffn_gate_exps.weight" || n == "ffn_down_exps.weight")
		c = { 2, { { ne * r, ne * (r + 1) } } };
	else if (n == "ffn_up_shexp.weight" || n == "ffn_gate_shexp.weight")
		c = { 1, { { nf * r, nf * (r + 1) } } };
	else if (n == "ffn_down_shexp.weight")
		c = { 0, { { nf * r, nf * (r + 1) } } };
	return c;
}

void Model::load(const std::string &path, const Slice &slice, bool private_mem)
{
	g.open(path);
	if (g.arch != "qwen4exp")
		die("%s: architecture %s, expected qwen4exp", path.c_str(), g.arch.c_str());
	hp.load(g);
	if (slice.first < 0) {
		first = 0;
		last = -1;
	} else {
		first = slice.first;
		last = slice.last < 0 ? hp.n_layer - 1 : slice.last;
		if (last >= hp.n_layer || first > last)
			die("layers %d-%d out of 0-%d", first, last, hp.n_layer - 1);
	}
	const bool has_last = has_layers() && last == hp.n_layer - 1;
	head_lo = slice.head_lo;
	head_hi = slice.head_hi < 0 ? (has_last ? hp.n_vocab : head_lo) : slice.head_hi;
	if (head_lo < 0 || head_hi > hp.n_vocab || head_lo > head_hi)
		die("head rows %lld-%lld out of 0-%d", (long long)head_lo, (long long)head_hi, hp.n_vocab);
	has_embd = has_layers() && first == 0;
	has_head = head_lo < head_hi;
	P = slice.P;
	rank = slice.rank;
	if (!has_layers() && !has_head)
		die("a node needs layers or rows of the head");
	if (has_layers() && has_head && !(has_last && (P > 1 || (head_lo == 0 && head_hi == hp.n_vocab))))
		die("a node with layers holds the head only with the last layer and all of it (unless split)");
	// split layers: whole heads, experts and slices of quantization blocks (Q8_0: 32) on every node,
	// a node's query heads within one KV head's group
	if (P < 1 || rank < 0 || rank >= P || hp.ssm_kheads % P || hp.ssm_vheads % hp.ssm_kheads || hp.n_head % P ||
	    (P > 1 && P < hp.n_head_kv) || hp.n_expert % P || hp.shexp_ff % P || (hp.shexp_ff / P) % 32 ||
	    (P > 1 && !has_layers()))
		die("split over %d nodes (rank %d): needs a divisor of %d key heads, %d query heads, %d experts and "
		    "%d/32 inner rows of the shared expert, at least %d, and layers", P, rank, hp.ssm_kheads, hp.n_head,
		    hp.n_expert, hp.shexp_ff, hp.n_head_kv);
	hl = hp;
	hl.ssm_kheads /= P;
	hl.ssm_vheads /= P;
	hl.n_head /= P;
	if (P > 1)
		hl.n_head_kv = 1;
	n_exp = hp.n_expert / P;
	e_lo = n_exp * rank;
	auto want = [&](const std::string &name) {
		int il;
		if (sscanf(name.c_str(), "blk.%d.", &il) == 1)
			return il >= first && il <= last;
		if (name.rfind("output", 0) == 0)
			return has_head;
		return false;
	};
	WeightSpec spec;
	spec.want = want;
	spec.cut = [&](const std::string &n) {	// output.weight: one row per token id
		return n == "output.weight" ? Cut{ 1, { { head_lo, head_hi } } } : split_cut(hp, n, P, rank);
	};
	// the matrices of matrix products may be repacked; not the conv kernels (reshaped in the graph)
	spec.repackable = [](const std::string &n) {
		return n.find("conv1d") == std::string::npos && n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0;
	};
	spec.is_id = [](const std::string &n) { return n.find("_exps.") != std::string::npos; };
	spec.n_used = hp.n_used;
	spec.private_mem = private_mem;
	g.drop_metadata();	// all read (hp): it does not stay in memory with the weights (a node of 200 MiB: 22 MiB of it)
	malloc_trim(0);		// and goes back to the system before the weights take their place (5 MiB of the heap)
	w.load(g, spec);
	bool ple = false;
	for (int64_t l : hp.ple_layers)
		ple = ple || (l >= first && l <= last);
	tables[TAB_EMBD] = table_info(g, TAB_EMBD, has_embd);
	tables[TAB_PLE] = table_info(g, TAB_PLE, ple);
	if (has_head) {
		out_norm = w.get("output_hc_norm.weight");
		out_down = w.get("output_hc_down.weight");
		out_up = w.get("output_hc_up.weight");
		output = w.get("output.weight");
	}
	L.assign(hp.n_layer, LayerW{});
	for (int il = first; il <= last; il++) {
		auto t = [&](const char *n) { return w.find(strf("blk.%d.%s", il, n)); };
		auto r = [&](const char *n) { return w.get(strf("blk.%d.%s", il, n)); };
		LayerW &l = L[il];
		l.hc_attn_norm = r("hc_attn_norm.weight");
		l.hc_attn_down_inject = r("hc_attn_down_inject.weight");
		l.hc_attn_up = r("hc_attn_up.weight");
		l.hc_ffn_norm = r("hc_ffn_norm.weight");
		l.hc_ffn_down_inject = r("hc_ffn_down_inject.weight");
		l.hc_ffn_up = r("hc_ffn_up.weight");
		if (hp.is_recurrent(il)) {
			l.qkvz = r("attn_qkv_gate.weight");
			l.ba = r("ssm_beta_alpha.weight");
			l.ssm_a = r("ssm_a");
			l.ssm_dt = r("ssm_dt.bias");
			l.conv1d = r("ssm_conv1d.weight");
			l.ssm_norm = r("ssm_norm.weight");
			l.ssm_out = r("ssm_out.weight");
		} else {
			l.wq = r("attn_q.weight");
			l.wk = r("attn_k.weight");
			l.wv = r("attn_v.weight");
			l.wo = r("attn_output.weight");
			if (hp.is_qsa(il)) {
				l.idx_q = r("indexer.q_proj.weight");
				l.idx_k = r("indexer.k_proj.weight");
				l.idx_q_norm = r("indexer.q_norm.weight");
				l.idx_k_norm = r("indexer.k_norm.weight");
			}
			l.q_norm = r("attn_q_norm.weight");
			l.k_norm = r("attn_k_norm.weight");
		}
		l.gate_inp = r("ffn_gate_inp.weight");
		l.up_exps = r("ffn_up_exps.weight");
		l.gate_exps = r("ffn_gate_exps.weight");
		l.down_exps = r("ffn_down_exps.weight");
		l.up_sh = t("ffn_up_shexp.weight");
		l.gate_sh = t("ffn_gate_shexp.weight");
		l.down_sh = t("ffn_down_shexp.weight");
		l.gate_inp_sh = t("ffn_gate_inp_shexp.weight");
		if (hp.is_ple(il)) {
			l.ple_key = r("ple_key.weight");
			l.ple_value = r("ple_value.weight");
			l.ple_norm_key = r("ple_norm_key.weight");
			l.ple_norm_query = r("ple_norm_query.weight");
			l.ple_norm_conv = r("ple_norm_conv.weight");
			l.ple_conv1d = r("ple_conv1d.weight");
		}
	}
}

void State::init(const Model &m, ggml_backend_t be, int n_ctx_)
{
	static std::atomic<uint64_t> next{ 1 };
	id = next++;
	const Hparams &hp = m.hl;	// this node's share of the heads
	n_ctx = (n_ctx_ + 255) / 256 * 256;	// llama.cpp pads the cells attention reads to 256
	first = m.first;
	last = m.last;
	P = m.P;
	rank = m.rank;
	kpool = hp.kpool;
	int n = 0;
	for (int il = m.first; il <= m.last; il++)
		n += 2 + hp.is_ple(il) + (hp.is_qsa(il) ? 2 : 0);
	ggml_init_params ip = { ggml_tensor_overhead() * (n + 1), nullptr, true };
	ctx = ggml_init(ip);
	conv.assign(hp.n_layer, nullptr);
	ssm.assign(hp.n_layer, nullptr);
	k.assign(hp.n_layer, nullptr);
	v.assign(hp.n_layer, nullptr);
	idx_raw.assign(hp.n_layer, nullptr);
	idx_pool.assign(hp.n_layer, nullptr);
	for (int il = m.first; il <= m.last; il++) {
		if (hp.is_recurrent(il)) {
			conv[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.conv_k - 1, hp.qkv_dim());
			ssm[il] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hp.ssm_state, hp.ssm_state, hp.ssm_vheads);
		} else {
			k[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hp.head_dim * hp.n_head_kv, n_ctx);
			v[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hp.head_dim * hp.n_head_kv, n_ctx);
		}
		if (hp.is_qsa(il)) {
			idx_raw[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hp.idx_dim, n_ctx);
			idx_pool[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hp.idx_dim, n_ctx / hp.kpool);
		}
		if (hp.is_ple(il))
			ple_hist = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (hp.ple_conv_k - 1) * hp.ple_ngram,
						      hp.hc * hp.n_embd);
	}
	buf = ggml_backend_alloc_ctx_tensors(ctx, be);
	clear();
}

State::~State()
{
	if (watch)
		watch->gone(*this);
	if (buf)
		ggml_backend_buffer_free(buf);
	if (ctx)
		ggml_free(ctx);
}

// The state's tensors in a fixed order (save, load), each with the bytes of it that a state of
// n_past positions has used: the first n_past cells of those with a row a cell (attention's keys and
// values, the indexer's keys), the first blocks holding them of the pooled keys, and all of the rest
// (the recurrent layers' state, the PLE history: of no position). A state's cells from n_past on
// were never written (init clears them; a step left half done drops the state), so these bytes are
// all of it.
template <class F> static void each_used(const State &s, int n_past, F f)
{
	const int64_t blocks = s.kpool > 0 ? (n_past + s.kpool - 1) / s.kpool : 0;
	auto rows = [&](ggml_tensor *t, int64_t n) { f(t, (size_t)std::min<int64_t>(n, t->ne[1]) * t->nb[1]); };
	for (const auto *vec : { &s.conv, &s.ssm })
		for (ggml_tensor *t : *vec)
			if (t)
				f(t, ggml_nbytes(t));
	for (const auto *vec : { &s.k, &s.v, &s.idx_raw })
		for (ggml_tensor *t : *vec)
			if (t)
				rows(t, n_past);
	for (ggml_tensor *t : s.idx_pool)
		if (t)
			rows(t, blocks);
	if (s.ple_hist)
		f(s.ple_hist, ggml_nbytes(s.ple_hist));
}

static constexpr int32_t STATE_MAGIC = 0x54534e4f;	// "ONST"

void State::save(std::vector<char> &out) const
{
	const int32_t head[8] = { STATE_MAGIC, n_past, (int32_t)tokens.size(), first, last, P, rank, n_ctx };
	size_t at = sizeof(head) + tokens.size() * sizeof(int32_t), total = at;
	each_used(*this, n_past, [&](ggml_tensor *, size_t n) { total += n; });
	out.resize(total);
	memcpy(out.data(), head, sizeof(head));
	if (!tokens.empty())
		memcpy(out.data() + sizeof(head), tokens.data(), tokens.size() * sizeof(int32_t));
	each_used(*this, n_past, [&](ggml_tensor *t, size_t n) {
		ggml_backend_tensor_get(t, out.data() + at, 0, n);
		at += n;
	});
}

int32_t State::n_past_of(const char *data, size_t n)
{
	int32_t head[8];
	if (n < sizeof(head))
		return -1;
	memcpy(head, data, sizeof(head));
	return head[0] == STATE_MAGIC ? head[1] : -1;
}

bool State::fits(const char *data, size_t n) const
{
	int32_t head[8];
	if (n < sizeof(head))
		return false;
	memcpy(head, data, sizeof(head));
	if (head[0] != STATE_MAGIC || head[1] < 0 || head[1] > n_ctx || head[2] < 0 || head[3] != first ||
	    head[4] != last || head[5] != P || head[6] != rank || head[7] != n_ctx)
		return false;
	size_t want = sizeof(head) + (size_t)head[2] * sizeof(int32_t);
	each_used(*this, head[1], [&](ggml_tensor *, size_t b) { want += b; });
	return n == want;
}

void State::load(const char *data, size_t n)
{
	if (!fits(data, n))
		die("state: %zu bytes that are not a state of layers %d-%d, rank %d of %d, %d cells", n, first, last, rank, P,
		    n_ctx);
	int32_t head[8];
	memcpy(head, data, sizeof(head));
	ggml_backend_buffer_clear(buf, 0);	// the cells from n_past on, as a state that never wrote them
	n_past = head[1];
	const int32_t *tok = (const int32_t *)(data + sizeof(head));
	tokens.assign(tok, tok + head[2]);
	size_t at = sizeof(head) + (size_t)head[2] * sizeof(int32_t);
	each_used(*this, n_past, [&](ggml_tensor *t, size_t b) {
		ggml_backend_tensor_set(t, data + at, 0, b);
		at += b;
	});
}

void State::clear()
{
	if (buf)
		ggml_backend_buffer_clear(buf, 0);
	tokens.clear();
	n_past = 0;
}

// Stage g's layers: as many as the others, give or take one. The first stage holds the dense part
// of the embeddings besides its layers and the last one the output head's rows, so the layers that
// do not divide evenly go to the stages between them first, then to the first, then to the last
// (40 layers in 14 stages: 2, 3 x 12, 2; on a node of 200 MiB a shard of three layers and the
// head's rows did not fit).
static int stage_layers(int G, int n_layer, int g)
{
	const int extra = n_layer % G;
	const int order = g == 0 ? std::max(G - 2, 0) : g == G - 1 ? G - 1 : g - 1;	// in taking one more
	return n_layer / G + (order < extra ? 1 : 0);
}

Slice shard_slice(int G, int P, int g, int k, int n_layer, int64_t n_vocab)
{
	Slice slice;
	slice.first = 0;
	for (int h = 0; h < g; h++)
		slice.first += stage_layers(G, n_layer, h);
	slice.last = slice.first + stage_layers(G, n_layer, g) - 1;
	if (slice.first > slice.last)
		die("%d stages for %d layers: stage %d has none", G, n_layer, g);
	slice.P = P;
	slice.rank = k;
	if (g == G - 1) {
		slice.head_lo = n_vocab * k / P;
		slice.head_hi = n_vocab * (k + 1) / P;
	} else
		slice.head_lo = slice.head_hi = 0;
	return slice;
}

std::vector<char> reduce_partials(const std::vector<std::vector<char>> &partials, bool head, std::string &why)
{
	if (partials.empty())
		return {};
	const size_t size = head ? 8 : partials[0].size();
	for (const auto &p : partials)
		if (p.size() != size || size % sizeof(float)) {
			why = "a partial sum of " + std::to_string(p.size()) + " bytes, not " + std::to_string(size);
			return {};
		}
	if (head) {
		size_t best = 0;
		for (size_t r = 1; r < partials.size(); r++) {
			float l, b;
			memcpy(&l, partials[r].data() + 4, 4);
			memcpy(&b, partials[best].data() + 4, 4);
			if (l > b)
				best = r;
		}
		return partials[best];
	}
	const size_t n = size / sizeof(float);
	std::vector<const float *> in;
	for (const auto &p : partials)
		in.push_back((const float *)p.data());
	std::vector<char> out(size);
	add_partials((float *)out.data(), in, n);
	return out;
}
