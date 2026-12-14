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

bool Hparams::splits(int P) const
{
	return P >= 1 && ssm_kheads % P == 0 && ssm_vheads % ssm_kheads == 0 && n_head % P == 0 && (P == 1 || P >= n_head_kv) &&
	       n_expert % P == 0 && shexp_ff % P == 0 && (shexp_ff / P) % 32 == 0 && n_embd % P == 0 && (n_embd / P) % 32 == 0;
}

std::pair<int64_t, int64_t> embd_share(const Hparams &hp, int P, int rank)
{
	const int64_t n = hp.n_embd / P;
	return { n * rank, n * (rank + 1) };
}

Hparams Hparams::share(int P) const
{
	if (!splits(P))
		die("split over %d nodes: needs a divisor of %d key heads, %d query heads, %d experts, %d/32 inner rows of "
		    "the shared expert and %d/32 of n_embd, at least %d", P, ssm_kheads, n_head, n_expert, shexp_ff, n_embd,
		    n_head_kv);
	Hparams h = *this;
	h.ssm_kheads /= P;
	h.ssm_vheads /= P;
	h.n_head /= P;
	if (P > 1)
		h.n_head_kv = 1;
	return h;
}

// The rank-th of P nodes' share of a layer tensor (docs/compute.md, Split layers): Gated
// DeltaNet by key heads (with the value heads that use them: value head h uses key head h mod Hk),
// QSA by query heads (with the one KV head they share), routed experts by id, the shared expert by
// its inner dimension, the mixes, the router and the PLE layer's products by the node's share of n_embd
// (embd_share): each mix's projection down's inputs of that share in each of the hc streams and its up's rows of
// it, the router's inputs of it, the PLE value's rows of it and the PLE key's rows of it in each stream. The rest
// (the shared expert's gate, norms, indexer, the PLE layer's convolution) every node holds whole.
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
	else if (n == "hc_attn_down_inject.weight" || n == "hc_attn_up.weight" || n == "hc_ffn_down_inject.weight" ||
		 n == "hc_ffn_up.weight") {
		const auto [lo, hi] = embd_share(hp, P, r);	// an up's rows, a down's inputs: the share in each stream
		c.dim = n == "hc_attn_up.weight" || n == "hc_ffn_up.weight" ? 1 : 0;
		for (int64_t st = 0; st < hp.hc; st++)
			c.segs.push_back({ st * hp.n_embd + lo, st * hp.n_embd + hi });
	} else if (n == "ffn_gate_inp.weight") {	// inputs: the share
		const auto [lo, hi] = embd_share(hp, P, r);
		c = { 0, { { lo, hi } } };
	} else if (n == "ple_value.weight") {		// rows: the share
		const auto [lo, hi] = embd_share(hp, P, r);
		c = { 1, { { lo, hi } } };
	} else if (n == "ple_key.weight") {		// rows: the share in each stream
		const auto [lo, hi] = embd_share(hp, P, r);
		c.dim = 1;
		for (int64_t st = 0; st < hp.hc; st++)
			c.segs.push_back({ st * hp.n_embd + lo, st * hp.n_embd + hi });
	}
	return c;
}

bool weight_repackable(const std::string &n)
{
	return n.find("conv1d") == std::string::npos && n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0;
}

Cut node_cut(const Hparams &hp, const std::string &name, int P, int rank, int64_t head_lo, int64_t head_hi)
{
	return name == "output.weight" ? Cut{ 1, { { head_lo, head_hi } } } : split_cut(hp, name, P, rank);	// a row a token id
}

namespace {

// What a node of slice holds of a model of hp (checked): its layers, its rows of the head, its share of split layers
struct Holding {
	int first = 0, last = -1;
	int64_t head_lo = 0, head_hi = 0;
	bool has_embd = false, has_head = false, has_head_mix = false;
	int P = 1, rank = 0;
	bool has_layers() const { return first <= last; }
};

Holding holding(const Hparams &hp, const Slice &slice)
{
	Holding h;
	if (slice.first < 0) {
		h.first = 0;
		h.last = -1;
	} else {
		h.first = slice.first;
		h.last = slice.last < 0 ? hp.n_layer - 1 : slice.last;
		if (h.last >= hp.n_layer || h.first > h.last)
			die("layers %d-%d out of 0-%d", h.first, h.last, hp.n_layer - 1);
	}
	const bool has_last = h.has_layers() && h.last == hp.n_layer - 1;
	h.head_lo = slice.head_lo;
	h.head_hi = slice.head_hi < 0 ? (has_last ? hp.n_vocab : h.head_lo) : slice.head_hi;
	if (h.head_lo < 0 || h.head_hi > hp.n_vocab || h.head_lo > h.head_hi)
		die("head rows %lld-%lld out of 0-%d", (long long)h.head_lo, (long long)h.head_hi, hp.n_vocab);
	h.has_embd = h.has_layers() && h.first == 0;
	h.has_head = h.head_lo < h.head_hi;
	h.has_head_mix = has_last;
	h.P = slice.P;
	h.rank = slice.rank;
	const int P = h.P, rank = h.rank;
	if (!h.has_layers() && !h.has_head)
		die("a node needs layers or rows of the head");
	// split layers (Hparams::splits: share() dies unless the layers split so)
	if (rank < 0 || rank >= P || (P > 1 && !h.has_layers()))
		die("split over %d nodes: rank %d, %s", P, rank, h.has_layers() ? "layers" : "no layers");
	(void)hp.share(P);
	return h;
}

WeightSpec spec_of(const Hparams &hp, const Holding &h, bool private_mem)
{
	WeightSpec spec;
	spec.want = [h](const std::string &name) {
		int il;
		if (sscanf(name.c_str(), "blk.%d.", &il) == 1)
			return il >= h.first && il <= h.last;
		if (name == "output.weight")
			return h.has_head;
		if (name.rfind("output", 0) == 0)	// the head's mix
			return h.has_head_mix;
		return false;
	};
	spec.cut = [hp, h](const std::string &n) { return node_cut(hp, n, h.P, h.rank, h.head_lo, h.head_hi); };
	spec.repackable = weight_repackable;
	spec.is_id = [](const std::string &n) { return n.find("_exps.") != std::string::npos; };
	spec.n_used = hp.n_used;
	spec.private_mem = private_mem;
	return spec;
}

} // namespace

WeightSpec shard_spec(const Hparams &hp, const Slice &slice, bool private_mem)
{
	return spec_of(hp, holding(hp, slice), private_mem);
}

// m's slice as holding h says, of a model of m.hp
static void hold(Model &m, const Holding &h)
{
	m.first = h.first;
	m.last = h.last;
	m.head_lo = h.head_lo;
	m.head_hi = h.head_hi;
	m.has_embd = h.has_embd;
	m.has_head = h.has_head;
	m.has_head_mix = h.has_head_mix;
	m.P = h.P;
	m.rank = h.rank;
	m.hl = m.hp.share(m.P);
	m.n_exp = m.hp.n_expert / m.P;
	m.e_lo = m.n_exp * m.rank;
}

bool Model::load(const std::string &path, const Slice &slice, bool private_mem, std::function<bool()> stop)
{
	g.open(path);
	if (g.arch != "qwen4exp")
		die("%s: architecture %s, expected qwen4exp", path.c_str(), g.arch.c_str());
	hp.load(g);
	const Holding h = holding(hp, slice);
	hold(*this, h);
	WeightSpec spec = spec_of(hp, h, private_mem);
	spec.stop = std::move(stop);
	g.drop_metadata();	// all read (hp): it does not stay in memory with the weights (a node of 200 MiB: 22 MiB of it)
	malloc_trim(0);		// and goes back to the system before the weights take their place (5 MiB of the heap)
	if (!w.load(g, spec))
		return false;
	wire(g);
	return true;
}

void Model::describe(const GgufModel &src, const Slice &slice)
{
	if (src.arch != "qwen4exp")
		die("architecture %s, expected qwen4exp", src.arch.c_str());
	hp.load(src);
	const Holding h = holding(hp, slice);
	hold(*this, h);
	w.describe(src, spec_of(hp, h, true));
	wire(src);
}

void Model::wire(const GgufModel &src)
{
	bool ple = false;
	for (int64_t l : hp.ple_layers)
		ple = ple || (l >= first && l <= last);
	tables[TAB_EMBD] = table_info(src, TAB_EMBD, has_embd);
	tables[TAB_PLE] = table_info(src, TAB_PLE, ple);
	if (has_head_mix) {
		out_norm = w.get("output_hc_norm.weight");
		out_down = w.get("output_hc_down.weight");
		out_up = w.get("output_hc_up.weight");
	}
	if (has_head)
		output = w.get("output.weight");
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

LayerState layer_state(ggml_context *ctx, const Hparams &hl, int il, int n_cells)
{
	LayerState s;
	if (hl.is_recurrent(il)) {
		s.conv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hl.conv_k - 1, hl.qkv_dim());
		s.ssm = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hl.ssm_state, hl.ssm_state, hl.ssm_vheads);
	} else {
		s.k = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hl.head_dim * hl.n_head_kv, n_cells);
		s.v = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hl.head_dim * hl.n_head_kv, n_cells);
	}
	if (hl.is_qsa(il)) {
		s.idx_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hl.idx_dim, n_cells);
		s.idx_pool = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hl.idx_dim, n_cells / hl.kpool);
	}
	if (hl.is_ple(il))
		s.ple_hist = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (hl.ple_conv_k - 1) * hl.ple_ngram, hl.hc * hl.n_embd);
	return s;
}

void State::init(const Model &m, ggml_backend_t be, int n_ctx_)
{
	static std::atomic<uint64_t> next{ 1 };
	id = next++;
	const Hparams &hp = m.hl;	// this node's share of the heads
	n_ctx = state_cells(n_ctx_);
	first = m.first;
	last = m.last;
	P = m.P;
	rank = m.rank;
	kpool = hp.kpool;
	ggml_init_params ip = { ggml_tensor_overhead() * (LayerState::MOST * (m.last - m.first + 1) + 1), nullptr, true };
	ctx = ggml_init(ip);
	conv.assign(hp.n_layer, nullptr);
	ssm.assign(hp.n_layer, nullptr);
	k.assign(hp.n_layer, nullptr);
	v.assign(hp.n_layer, nullptr);
	idx_raw.assign(hp.n_layer, nullptr);
	idx_pool.assign(hp.n_layer, nullptr);
	for (int il = m.first; il <= m.last; il++) {
		const LayerState ls = layer_state(ctx, hp, il, n_ctx);
		conv[il] = ls.conv;
		ssm[il] = ls.ssm;
		k[il] = ls.k;
		v[il] = ls.v;
		idx_raw[il] = ls.idx_raw;
		idx_pool[il] = ls.idx_pool;
		if (ls.ple_hist)
			ple_hist = ls.ple_hist;
	}
	if (!be) {	// no data (State::init's note)
		for (ggml_tensor *t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t))
			t->buffer = no_data_buffer();
		return;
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

Slice shard_slice(const Stages &st, int P, int g, int k, int64_t n_vocab)
{
	const int G = st.G();
	if (g < 0 || g >= G || st.begin(g) >= st.end(g))
		die("stage %d of %d: no layers", g, G);
	Slice slice;
	slice.first = st.begin(g);
	slice.last = st.end(g) - 1;
	slice.P = P;
	slice.rank = k;
	std::tie(slice.head_lo, slice.head_hi) = head_rows(G * P, g * P + k, n_vocab);
	return slice;
}

std::pair<int64_t, int64_t> head_rows(int S, int q, int64_t n_vocab)
{
	return { n_vocab * q / S, n_vocab * (q + 1) / S };
}

std::vector<char> reduce_partials(const std::vector<std::vector<char>> &partials, size_t added, bool head, std::string &why)
{
	if (partials.empty())
		return {};
	if (head)
		added = 0;
	for (const auto &p : partials)
		if (head ? p.empty() || p.size() % 8 : p.size() < added || added % sizeof(float)) {
			why = "a partial sum of " + std::to_string(p.size()) + " bytes, " +
			      (head ? std::string("not of bests of 8") : "of which " + std::to_string(added) + " to add");
			return {};
		}
	if (head) {
		const char *best = partials[0].data();
		for (const auto &p : partials)
			for (size_t o = 0; o < p.size(); o += 8) {
				int32_t t, bt;
				float l, bl;
				memcpy(&t, p.data() + o, 4);
				memcpy(&l, p.data() + o + 4, 4);
				memcpy(&bt, best, 4);
				memcpy(&bl, best + 4, 4);
				if (l > bl || (l == bl && t < bt))
					best = p.data() + o;
			}
		return std::vector<char>(best, best + 8);
	}
	std::vector<char> out;
	std::vector<const float *> in;
	for (const auto &p : partials) {
		out.insert(out.end(), p.begin(), p.end() - (long)added);
		in.push_back((const float *)(p.data() + p.size() - added));
	}
	const size_t own = out.size();
	out.resize(own + added);
	add_partials((float *)(out.data() + own), in, added / sizeof(float));
	return out;
}
