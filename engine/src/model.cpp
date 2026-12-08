#include "model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <ctime>

#include "ggml-cpu.h"
#include "util.h"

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
	recurrent = g.key_arr_i(std::string(A) + "attention.recurrent_layers");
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

// The rank-th of P nodes' share of a layer tensor (the design notes, section 2): Gated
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

void Model::load(const std::string &path, const Part &part, bool private_mem)
{
	g.open(path);
	if (g.arch != "qwen4exp")
		die("%s: architecture %s, expected qwen4exp", path.c_str(), g.arch.c_str());
	hp.load(g);
	if (part.first < 0) {
		first = 0;
		last = -1;
	} else {
		first = part.first;
		last = part.last < 0 ? hp.n_layer - 1 : part.last;
		if (last >= hp.n_layer || first > last)
			die("layers %d-%d out of 0-%d", first, last, hp.n_layer - 1);
	}
	const bool has_last = has_layers() && last == hp.n_layer - 1;
	head_lo = part.head_lo;
	head_hi = part.head_hi < 0 ? (has_last ? hp.n_vocab : head_lo) : part.head_hi;
	if (head_lo < 0 || head_hi > hp.n_vocab || head_lo > head_hi)
		die("head rows %lld-%lld out of 0-%d", (long long)head_lo, (long long)head_hi, hp.n_vocab);
	has_embd = has_layers() && first == 0;
	has_head = head_lo < head_hi;
	P = part.P;
	rank = part.rank;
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
		if (name == "token_embd.weight")
			return has_embd;
		if (name == "per_layer_token_embd.weight") {
			for (int64_t l : hp.ple_layers)
				if (l >= first && l <= last)
					return true;
			return false;
		}
		if (name.rfind("output", 0) == 0)
			return has_head;
		return false;
	};
	WeightSpec spec;
	spec.want = want;
	spec.cut = [&](const std::string &n) {	// output.weight: one row per token id
		return n == "output.weight" ? Cut{ 1, { { head_lo, head_hi } } } : split_cut(hp, n, P, rank);
	};
	// tables read a row per token stay mapped, read on demand: the n-gram table and the token
	// embeddings (with split layers every node of group 0 has them; a node keeps them on disk)
	spec.lazy = [](const std::string &n) { return n == "per_layer_token_embd.weight" || n == "token_embd.weight"; };
	// the matrices of matrix products may be repacked; not the tables read with get_rows, not
	// the conv kernels (reshaped in the graph)
	spec.repackable = [](const std::string &n) {
		return n.find("token_embd") == std::string::npos && n.find("conv1d") == std::string::npos && n.size() > 7 &&
		       n.compare(n.size() - 7, 7, ".weight") == 0;
	};
	spec.is_id = [](const std::string &n) { return n.find("_exps.") != std::string::npos; };
	spec.n_used = hp.n_used;
	spec.private_mem = private_mem;
	w.load(g, spec);
	if (has_embd)
		tok_embd = w.get("token_embd.weight");
	ple_table = w.find("per_layer_token_embd.weight");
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
	const Hparams &hp = m.hl;	// this node's share of the heads
	n_ctx = (n_ctx_ + 255) / 256 * 256;	// llama.cpp pads the cells attention reads to 256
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

void State::clear()
{
	if (buf)
		ggml_backend_buffer_clear(buf, 0);
	tokens.clear();
	n_past = 0;
}

Runner::Runner(Model &m_, ggml_backend_t be_) : m(m_), be(be_)
{
	ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
	for (const auto &[name, t] : m.w.index)
		weights.insert(t);
	ggml_init_params ip = { ggml_graph_overhead_custom(1, false), nullptr, true };
	one_ctx = ggml_init(ip);
	one = ggml_new_graph_custom(one_ctx, 1, false);
}

Runner::~Runner()
{
	ggml_gallocr_free(ga);
	ggml_free(one_ctx);
}

void Runner::pad_point()
{
	const uint64_t now = thread_cpu_ns();
	if (pad_sw > 0 && pad_mark && now > pad_mark) {
		const uint64_t add = (uint64_t)(pad_sw * (now - pad_mark));
		spin_ns(add);
		pad_ns += add;
	}
	pad_mark = thread_cpu_ns();
}

// a core's cache on the emulated machine (a Raspberry Pi 5's L2): ops on more data than this read it
// from memory
static constexpr size_t CACHE_BYTES = 512 * 1024;

void Runner::compute(ggml_cgraph *gf)
{
	if (pad_ops <= 0 && pad_sw <= 0) {
		if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS)
			die("compute failed");
		return;
	}
	// op by op, the same ops in the same order: the same numbers. Running one op alone costs some CPU
	// beyond the op (the least seen on ops that do nothing), which is not padded.
	for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
		ggml_tensor *t = ggml_graph_node(gf, i);
		ggml_graph_clear(one);
		ggml_graph_add_node(one, t);
		const uint64_t w0 = mono_ns(), c0 = thread_cpu_ns();
		if (ggml_backend_graph_compute(be, one) != GGML_STATUS_SUCCESS)
			die("compute failed");
		const uint64_t cpu = thread_cpu_ns() - c0;
		const bool empty = t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
				   t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;	// no work, only metadata
		if (empty) {
			op_overhead = std::min(op_overhead, cpu);
			continue;
		}
		const uint64_t wall = mono_ns() - w0;
		if ((t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) && weights.count(t->src[0])) {
			mem_ns += wall;		// memory bound: the bandwidth cap stands for the slower machine's
			continue;
		}
		// other ops: the time their data takes from memory, if it does not stay in a core's cache (a
		// DeltaNet state on a node with all its heads), is the cap's; only the rest is the CPU's
		size_t bytes = ggml_nbytes(t);
		for (int k = 0; k < GGML_MAX_SRC && t->src[k]; k++)
			bytes += ggml_nbytes(t->src[k]);
		const uint64_t dram = bytes > CACHE_BYTES && pad_bw > 0 ? (uint64_t)(bytes / pad_bw) : 0;
		if (dram)
			mem_ns += std::min(wall, dram);
		const uint64_t over = op_overhead == UINT64_MAX ? 0 : op_overhead;
		const uint64_t work = cpu > over + dram ? cpu - over - dram : 0;
		const uint64_t add = (uint64_t)(pad_ops * work);
		spin_ns(add);
		pad_ns += add;
	}
	pad_mark = thread_cpu_ns();
}

// ---------------------------------------------------------------- graph pieces

namespace {

// QSA's inputs for one step, shared by the node's QSA layers. One sequence, cell i = position i,
// blocks of kpool cells in order; see the design notes for what llama.cpp computes.
struct QsaIn {
	ggml_tensor *k_idxs = nullptr;		// I64 [T]: the cells of this step's tokens
	ggml_tensor *new_cells = nullptr;	// I32 [kpool * n_new]: members of the blocks this step completes
	ggml_tensor *new_rows = nullptr;	// I64 [n_new]: their block numbers
	ggml_tensor *new_pos = nullptr;		// I32 [4 * n_new]: rope position of each, its first member, in all 4 sections
	ggml_tensor *pool_ids = nullptr;	// I32 [n_pool]: the blocks to score, in order; padding reads block 0
	ggml_tensor *pool_mask = nullptr;	// F16 [n_pool, T]: 0 where a block lies wholly at or before the token
	ggml_tensor *pool_idxs = nullptr;	// I32 [kpool, n_pool]: each block's cells, n_kv for padding
	ggml_tensor *tail_idxs = nullptr;	// I32 [kpool - 1, T]: the token's incomplete block back from it, n_kv for none
	int n_pool = 0, n_new = 0, n_top = 0;
	std::vector<int64_t> k_idxs_v, new_rows_v;
	std::vector<int32_t> new_cells_v, new_pos_v, pool_ids_v, pool_idxs_v, tail_idxs_v;
	std::vector<ggml_fp16_t> pool_mask_v;

	void build(ggml_context *ctx, const Hparams &hp, int n_past, int T, int n_kv)
	{
		const int kp = hp.kpool, n_end = n_past + T, n_blocks = n_end / kp;
		n_pool = std::max(64, (n_blocks + 1 + 63) / 64 * 64);	// llama.cpp's padding: at least one spare
		n_top = std::min(n_pool, hp.qsa_budget / kp);
		const int b_lo = n_past / kp;				// the block of the first token
		n_new = std::max(0, n_blocks - b_lo);
		auto input = [&](ggml_type t, int64_t n0, int64_t n1 = 1) {
			ggml_tensor *x = n1 > 1 ? ggml_new_tensor_2d(ctx, t, n0, n1) : ggml_new_tensor_1d(ctx, t, n0);
			ggml_set_input(x);
			return x;
		};
		k_idxs = input(GGML_TYPE_I64, T);
		for (int i = 0; i < T; i++)
			k_idxs_v.push_back(n_past + i);
		if (n_new > 0) {
			new_cells = input(GGML_TYPE_I32, kp * n_new);
			new_rows = input(GGML_TYPE_I64, n_new);
			new_pos = input(GGML_TYPE_I32, 4 * n_new);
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
		pool_ids = input(GGML_TYPE_I32, n_pool);
		pool_idxs = input(GGML_TYPE_I32, kp, n_pool);
		for (int b = 0; b < n_pool; b++) {
			pool_ids_v.push_back(b < n_blocks ? b : 0);
			for (int k = 0; k < kp; k++)
				pool_idxs_v.push_back(b < n_blocks ? kp * b + k : n_kv);
		}
		pool_mask = input(GGML_TYPE_F16, n_pool, T);
		tail_idxs = input(GGML_TYPE_I32, kp - 1, T);
		const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
		for (int t = 0; t < T; t++) {
			const int p = n_past + t, nv = std::min(n_blocks, (p + 1) / kp), n_tail = (p + 1) % kp;
			for (int b = 0; b < n_pool; b++)
				pool_mask_v.push_back(b < nv ? zero : ninf);
			for (int k = 0; k < kp - 1; k++)
				tail_idxs_v.push_back(k < n_tail ? p - k : n_kv);
		}
	}

	void set() const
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
};

struct G {
	ggml_context *ctx;
	const Hparams &hp;
	int T;
	std::vector<std::pair<std::string, ggml_tensor *>> *probes;

	// keep t for checking under llama.cpp's name for it ("<name>-<il>" inside a layer); free when off.
	// A view gets a copy of its own: its memory is its source's, which the allocator may reuse once
	// the source's last reader is done, whatever flags the view carries. The copies are added to
	// the graph at the end (Runner::step), so the computation itself does not change.
	ggml_tensor *probe(ggml_tensor *t, const char *name, int il = -1)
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

	ggml_tensor *norm(ggml_tensor *x, ggml_tensor *w)
	{
		return ggml_mul(ctx, ggml_rms_norm(ctx, x, hp.eps), w);
	}

	// RMSNorm over one hc stream, then the [n_embd, hc] gamma (stored flat)
	ggml_tensor *grouped_norm(ggml_tensor *x, ggml_tensor *w)
	{
		ggml_tensor *t = ggml_reshape_3d(ctx, x, hp.n_embd, hp.hc, T);
		return ggml_mul(ctx, ggml_rms_norm(ctx, t, hp.eps), ggml_reshape_2d(ctx, w, hp.n_embd, hp.hc));
	}

	struct Mix {
		ggml_tensor *cur, *inject;
	};

	// hyper-connection pre-mix: [n_embd, hc, T] -> mixed [n_embd, T] and scatter weights [hc, T]
	// fused: the sigmoid gate and the stream mean as one op, as llama.cpp does inside the layers.
	// probe_il: probe hc_norm/hc_gate/hc_mixed of layer probe_il. Only the FFN mix is probed:
	// llama.cpp gives both mixes of a layer the same names and dump-ref keeps the second one.
	Mix hc_mix(ggml_tensor *x, ggml_tensor *w_norm, ggml_tensor *w_down, ggml_tensor *w_up, bool has_inject, bool fused,
		   int probe_il = -1)
	{
		auto pr = [&](ggml_tensor *t, const char *n) { return probe_il >= 0 ? probe(t, n, probe_il) : t; };
		const int hc = hp.hc, hc_dim = hc * hp.n_embd;
		ggml_tensor *xn = pr(ggml_reshape_2d(ctx, grouped_norm(x, w_norm), hc_dim, T), "hc_norm");
		ggml_tensor *lo, *inject = nullptr;
		ggml_tensor *li = ggml_scale(ctx, ggml_mul_mat(ctx, w_down, xn), 1.0f / hc);
		if (has_inject) {
			const int64_t n_lo = w_down->ne[1] - hc;
			lo = ggml_view_2d(ctx, li, n_lo, T, li->nb[1], 0);
			inject = ggml_view_2d(ctx, li, hc, T, li->nb[1], ggml_row_size(li->type, n_lo));
		} else
			lo = li;
		ggml_tensor *gate = pr(ggml_mul_mat(ctx, w_up, ggml_silu(ctx, lo)), "hc_gate");
		if (fused)
			return { pr(ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, xn, hp.n_embd, hc, T),
							   ggml_reshape_3d(ctx, gate, hp.n_embd, hc, T), 1.0f / hc), "hc_mixed"),
				 inject };
		ggml_tensor *gated = ggml_reshape_3d(ctx, ggml_mul(ctx, xn, ggml_sigmoid(ctx, gate)), hp.n_embd, hc, T);
		const size_t nb1 = ggml_row_size(gated->type, hp.n_embd) * hc;
		ggml_tensor *mixed = ggml_cont(ctx, ggml_view_2d(ctx, gated, hp.n_embd, T, nb1, 0));
		for (int c = 1; c < hc; c++)
			mixed = ggml_add(ctx, mixed, ggml_view_2d(ctx, gated, hp.n_embd, T, nb1,
								  ggml_row_size(gated->type, hp.n_embd) * c));
		return { ggml_scale(ctx, mixed, 1.0f / hc), inject };
	}

	// res + block * 2*sigmoid(inject), every stream with its own weight (one fused op)
	ggml_tensor *hc_combine(ggml_tensor *res, ggml_tensor *block, ggml_tensor *inject)
	{
		ggml_tensor *w = ggml_scale(ctx, ggml_sigmoid(ctx, inject), 2.0f);
		return ggml_dsv4_hc_post(ctx, block, res, w, nullptr);
	}

	struct Route {
		ggml_tensor *sel, *wts;		// I32 [n_used, T]: the experts in order; F32 [1, n_used, T]: their weights
	};

	// the router: every token's n_used experts and their normalized weights
	Route route(const LayerW &l, ggml_tensor *x, int il)
	{
		const int n_used = hp.n_used;
		ggml_tensor *probs = probe(ggml_soft_max(ctx, ggml_mul_mat(ctx, l.gate_inp, x)), "ffn_moe_probs", il);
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
	ggml_tensor *experts(const LayerW &l, ggml_tensor *x, ggml_tensor *ids, ggml_tensor *wts, int il)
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
	ggml_tensor *shared(const LayerW &l, ggml_tensor *x, int il)
	{
		ggml_tensor *sh = ggml_mul_mat(ctx, l.down_sh, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, l.gate_sh, x),
										   ggml_mul_mat(ctx, l.up_sh, x)));
		return probe(ggml_mul(ctx, sh, ggml_sigmoid(ctx, ggml_mul_mat(ctx, l.gate_inp_sh, x))), "ffn_shexp_gated", il);
	}

	ggml_tensor *ffn(const LayerW &l, ggml_tensor *x, int il)
	{
		Route r = route(l, x, il);
		ggml_tensor *out = experts(l, x, r.sel, r.wts, il);
		return l.up_sh ? ggml_add(ctx, out, shared(l, x, il)) : out;
	}

	ggml_tensor *l2norm(ggml_tensor *x)
	{
		const float n = x->ne[0];
		return ggml_scale(ctx, ggml_rms_norm(ctx, x, hp.eps / n), 1.0f / sqrtf(n));
	}

	// [state_cols, C] history + this step's [C, T] (as x, possibly a view) -> [state_cols + T, C];
	// the last state_cols columns go back into the state
	ggml_tensor *with_history(ggml_tensor *state, ggml_tensor *x3, std::vector<ggml_tensor *> &stores)
	{
		const int64_t cols = state->ne[0], C = state->ne[1];
		ggml_tensor *s3 = ggml_reshape_3d(ctx, state, cols, C, 1);
		ggml_tensor *in = ggml_concat(ctx, s3, ggml_transpose(ctx, x3), 0);
		ggml_tensor *tail = ggml_view_3d(ctx, in, cols, C, 1, in->nb[1], in->nb[2], ggml_row_size(in->type, T));
		stores.push_back(ggml_cpy(ctx, tail, s3));
		return in;
	}

	ggml_tensor *deltanet(const LayerW &l, State &st, int il, ggml_tensor *x, std::vector<ggml_tensor *> &stores)
	{
		const int S = hp.ssm_state, Hk = hp.ssm_kheads, Hv = hp.ssm_vheads, qkv = hp.qkv_dim();
		ggml_tensor *qkvz = probe(ggml_mul_mat(ctx, l.qkvz, x), "linear_attn_qkvz", il);	// [qkv + S*Hv, T]
		ggml_tensor *qkv3 = ggml_view_3d(ctx, qkvz, qkv, T, 1, qkvz->nb[1], qkvz->nb[1] * T, 0);
		ggml_tensor *z = ggml_view_2d(ctx, qkvz, S * Hv, T, qkvz->nb[1], ggml_row_size(qkvz->type, qkv));
		ggml_tensor *ba = ggml_mul_mat(ctx, l.ba, x);					// [2*Hv, T]
		ggml_tensor *beta = ggml_view_4d(ctx, ba, 1, Hv, T, 1, ggml_element_size(ba), ba->nb[1], ba->nb[1] * T, 0);
		ggml_tensor *alpha = ggml_view_3d(ctx, ba, Hv, T, 1, ba->nb[1], ba->nb[1] * T, ggml_row_size(ba->type, Hv));
		beta = ggml_sigmoid(ctx, beta);
		ggml_tensor *g = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, l.ssm_dt)), l.ssm_a);
		g = ggml_reshape_4d(ctx, g, 1, Hv, T, 1);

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
		ggml_tensor *z4 = ggml_view_4d(ctx, z, S, Hv, T, 1, ggml_row_size(z->type, S), z->nb[1], z->nb[1] * T, 0);
		ggml_tensor *on = ggml_mul(ctx, norm(o, l.ssm_norm), ggml_sigmoid(ctx, z4));
		ggml_tensor *fo = probe(ggml_reshape_2d(ctx, on, S * Hv, T), "final_output", il);
		return probe(ggml_mul_mat(ctx, l.ssm_out, fo), "linear_attn_out", il);
	}

	ggml_tensor *rope(ggml_tensor *x, ggml_tensor *pos)
	{
		int sec[4] = { hp.sections[0], hp.sections[1], hp.sections[2], hp.sections[3] };
		return ggml_rope_multi(ctx, x, pos, nullptr, hp.n_rot, sec, GGML_ROPE_TYPE_IMROPE, 0, hp.rope_base, 1.0f,
				       0.0f, 1.0f, 32.0f, 1.0f);
	}

	// QSA's selection as a mask over the n_kv cells attention reads: the indexer scores every
	// block of kpool cells wholly at or before the token with a pooled key, the top qsa_budget /
	// kpool blocks and the token's incomplete block stay (0), the rest is -inf. The raw keys and the
	// pooled keys are kept in f16, as in llama.cpp's indexer cache.
	ggml_tensor *qsa_mask(ggml_cgraph *gf, const LayerW &l, State &st, int il, ggml_tensor *x, ggml_tensor *pos,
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
	ggml_tensor *attention(ggml_cgraph *gf, const LayerW &l, State &st, int il, ggml_tensor *x, ggml_tensor *pos,
			       ggml_tensor *mask, int n_past, int n_kv, const QsaIn &qi)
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
		ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_reshape_2d(ctx, k, D * Hkv, T),
						       ggml_view_2d(ctx, kc, D * Hkv, T, kc->nb[1], kc->nb[1] * n_past)));
		ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_reshape_2d(ctx, v, D * Hkv, T),
						       ggml_view_2d(ctx, vc, D * Hkv, T, vc->nb[1], vc->nb[1] * n_past)));
		ggml_tensor *kv = ggml_permute(ctx, ggml_view_3d(ctx, kc, D, Hkv, n_kv, ggml_row_size(kc->type, D), kc->nb[1], 0),
					       0, 2, 1, 3);
		ggml_tensor *vv = ggml_permute(ctx, ggml_view_3d(ctx, vc, D, Hkv, n_kv, ggml_row_size(vc->type, D), vc->nb[1], 0),
					       0, 2, 1, 3);
		ggml_tensor *a = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), kv, vv, mask,
						     1.0f / sqrtf((float)D), 0.0f, 0.0f);
		a = probe(ggml_reshape_2d(ctx, a, D * H, T), "attn_pregate", il);
		return probe(ggml_mul_mat(ctx, l.wo, ggml_mul(ctx, a, ggml_sigmoid(ctx, gate))), "attn_output", il);
	}

	ggml_tensor *ple(const LayerW &l, State &st, ggml_tensor *table, ggml_tensor *rows, ggml_tensor *res,
			 std::vector<ggml_tensor *> &stores)
	{
		const int hc = hp.hc, hc_dim = hc * hp.n_embd;
		ggml_tensor *emb = ggml_reshape_2d(ctx, ggml_get_rows(ctx, table, rows), hp.ple_dim * hp.ple_heads, T);
		ggml_tensor *key = grouped_norm(ggml_mul_mat(ctx, l.ple_key, emb), l.ple_norm_key);
		ggml_tensor *value = ggml_mul_mat(ctx, l.ple_value, emb);
		ggml_tensor *query = grouped_norm(res, l.ple_norm_query);
		ggml_tensor *s = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, key, query)), 1.0f / sqrtf((float)hp.n_embd));
		ggml_tensor *mag = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, s), 1e-6f, INFINITY));
		ggml_tensor *gate = ggml_sigmoid(ctx, ggml_mul(ctx, ggml_sgn(ctx, s), mag));
		ggml_tensor *v3 = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, value, hp.n_embd, 1, T), hp.n_embd, hc, T, 1);
		ggml_tensor *gated = ggml_mul(ctx, v3, gate);					// [n_embd, hc, T]
		ggml_tensor *normd = ggml_reshape_3d(ctx, grouped_norm(ggml_reshape_2d(ctx, gated, hc_dim, T), l.ple_norm_conv),
						     hc_dim, T, 1);
		ggml_tensor *padded = with_history(st.ple_hist, normd, stores);	// [hist + T, hc_dim, 1]
		ggml_tensor *p2 = ggml_reshape_3d(ctx, padded, padded->ne[0], 1, hc_dim);
		ggml_tensor *kshape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.ple_conv_k, 1);
		ggml_tensor *im = ggml_im2col(ctx, kshape, p2, 1, 0, 0, 0, hp.ple_ngram, 0, false, GGML_TYPE_F32);
		ggml_tensor *xi = ggml_reshape_4d(ctx, im, hp.ple_conv_k, T, hc_dim, 1);
		ggml_tensor *y = ggml_mul_mat(ctx, ggml_reshape_3d(ctx, l.ple_conv1d, hp.ple_conv_k, 1, hc_dim), xi);
		y = ggml_cont(ctx, ggml_permute(ctx, y, 2, 1, 0, 3));
		ggml_tensor *co = ggml_reshape_3d(ctx, ggml_silu(ctx, ggml_reshape_3d(ctx, y, hc_dim, T, 1)), hp.n_embd, hc, T);
		return ggml_add(ctx, res, ggml_add(ctx, gated, co));
	}
};

// The output head (this node's rows of it) on the hidden state res [n_embd, hc, T]: logits of
// every position, or of the last one (the head is per token, so taking the last position first
// gives the same numbers).
ggml_tensor *head_graph(G &g, const Model &m, ggml_tensor *res, bool all_logits)
{
	const int T = res->ne[2];
	ggml_tensor *r = res;
	if (!all_logits && T > 1)
		r = ggml_view_3d(g.ctx, res, g.hp.n_embd, g.hp.hc, 1, res->nb[1], res->nb[2], res->nb[2] * (T - 1));
	G hg{ g.ctx, g.hp, (int)r->ne[2], g.probes };
	ggml_tensor *hn = hg.hc_mix(ggml_cont(g.ctx, r), m.out_norm, m.out_down, m.out_up, false, false).cur;
	g.probe(hn, "result_norm");
	return g.probe(ggml_mul_mat(g.ctx, m.output, hn), "result_output");
}

} // namespace

// PLE n-gram rows of the T tokens just appended to st.tokens (see the design notes)
static void ple_rows(const Hparams &hp, const std::vector<int32_t> &toks, int T, std::vector<int32_t> &rows)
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
static int kv_cells(const State &st, int n_end)
{
	return std::min(st.n_ctx, std::max(256, (n_end + 255) / 256 * 256));
}

// RoPE positions of T tokens from n_past, in the 4 sections (the last one 0, as llama.cpp's text)
static std::vector<int32_t> rope_positions(int n_past, int T)
{
	std::vector<int32_t> pos(4 * T);
	for (int i = 0; i < T; i++) {
		pos[0 * T + i] = pos[1 * T + i] = pos[2 * T + i] = n_past + i;
		pos[3 * T + i] = 0;
	}
	return pos;
}

// the causal mask [n_kv, T]: an attention layer without an indexer reads it
static std::vector<ggml_fp16_t> causal_mask(int n_past, int T, int n_kv)
{
	std::vector<ggml_fp16_t> mask((size_t)n_kv * T);
	const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
	for (int i = 0; i < T; i++)
		for (int j = 0; j < n_kv; j++)
			mask[(size_t)i * n_kv + j] = j <= n_past + i ? zero : ninf;
	return mask;
}

// One graph per step. The state is read and written by the same graph, and ggml runs the nodes
// in the order they were added, so the order is part of the correctness:
//   - a QSA layer stores this step's keys and values before its attention reads the cache
//     (added right there, in attention());
//   - recurrent state (DeltaNet conv and ssm state, PLE conv history) is read by its layer and
//     written back at the very end (collected in `stores`, added after the output).
void Runner::step(State &st, const StepIn &in, StepOut &out)
{
	const Hparams &hp = m.hl;
	const int T = in.T, n_past = st.n_past, n_end = n_past + T, n_kv = kv_cells(st, n_end);
	const int32_t *tokens = in.tokens;
	const bool all_logits = in.all_logits, head = m.has_head && !in.skip_head;
	if (T <= 0 || T > UBATCH)
		die("a step of %d tokens: 1 to %d", T, UBATCH);
	if (!m.has_layers())
		die("this node has no layers: Runner::head");
	if (n_end > st.n_ctx)
		die("context %d exceeds %d", n_end, st.n_ctx);
	if (m.has_embd && !tokens)
		die("the first node needs the token ids");
	if (!m.has_embd && !in.hidden)
		die("this node needs the hidden state of the node before");
	const uint64_t t0 = mono_ns();
	const size_t n_nodes = 32768;
	ggml_init_params ip = { ggml_tensor_overhead() * n_nodes + ggml_graph_overhead_custom(n_nodes, false), nullptr, true };
	ggml_context *ctx = ggml_init(ip);
	ggml_cgraph *gf = ggml_new_graph_custom(ctx, n_nodes, false);
	out_probes.clear();
	std::vector<std::pair<std::string, ggml_tensor *>> named;
	G g{ ctx, hp, T, probes ? &named : nullptr };
	std::vector<ggml_tensor *> stores;

	ggml_tensor *t_tok = nullptr, *t_in = nullptr, *t_rows = nullptr;
	ggml_tensor *t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * T);
	ggml_set_input(t_pos);
	ggml_tensor *t_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, T);
	ggml_set_input(t_mask);
	ggml_tensor *res;
	if (m.has_embd) {
		t_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
		ggml_set_input(t_tok);
		ggml_tensor *e = ggml_get_rows(ctx, m.tok_embd, t_tok);
		res = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, e, hp.n_embd, 1, T), hp.n_embd, hp.hc, T, 1);
		g.probe(res, "hc_init");
	} else {
		t_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hp.n_embd, hp.hc, T);
		ggml_set_input(t_in);
		res = t_in;
	}
	if (m.ple_table) {
		t_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, hp.ple_heads * T);
		ggml_set_input(t_rows);
	}
	QsaIn qi;
	for (int il = m.first; il <= m.last; il++)
		if (hp.is_qsa(il)) {
			qi.build(ctx, hp, n_past, T, n_kv);
			break;
		}

	for (int il = m.first; il <= m.last; il++) {
		const LayerW &l = m.L[il];
		if (hp.is_ple(il))
			res = g.ple(l, st, m.ple_table, t_rows, res, stores);
		G::Mix am = g.hc_mix(res, l.hc_attn_norm, l.hc_attn_down_inject, l.hc_attn_up, true, true);
		ggml_tensor *cur = hp.is_recurrent(il) ? g.deltanet(l, st, il, am.cur, stores)
						       : g.attention(gf, l, st, il, am.cur, t_pos, t_mask, n_past, n_kv, qi);
		res = g.hc_combine(res, cur, am.inject);
		G::Mix fm = g.hc_mix(res, l.hc_ffn_norm, l.hc_ffn_down_inject, l.hc_ffn_up, true, true, il);
		cur = g.probe(g.ffn(l, fm.cur, il), "ffn_out", il);
		res = g.probe(g.hc_combine(res, cur, fm.inject), "l_last", il);
	}

	ggml_tensor *t_out = head ? head_graph(g, m, res, all_logits) : res;
	ggml_set_output(t_out);
	ggml_build_forward_expand(gf, t_out);
	for (ggml_tensor *s : stores)
		ggml_build_forward_expand(gf, s);
	for (const auto &[name, t] : named)	// probe copies of views (G::probe)
		ggml_build_forward_expand(gf, t);

	if (!ggml_gallocr_alloc_graph(ga, gf))
		die("cannot allocate the compute graph");

	const std::vector<int32_t> pos = rope_positions(n_past, T);
	if (t_pos->buffer)	// inputs no op reads are not allocated (a range without QSA layers)
		ggml_backend_tensor_set(t_pos, pos.data(), 0, pos.size() * sizeof(int32_t));
	if (t_mask->buffer) {	// only attention layers without an indexer read it
		const std::vector<ggml_fp16_t> mask = causal_mask(n_past, T, n_kv);
		ggml_backend_tensor_set(t_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
	}
	qi.set();
	if (tokens)
		st.tokens.insert(st.tokens.end(), tokens, tokens + T);
	if (t_tok)
		ggml_backend_tensor_set(t_tok, tokens, 0, T * sizeof(int32_t));
	if (t_in)
		ggml_backend_tensor_set(t_in, in.hidden, 0, (size_t)hp.n_embd * hp.hc * T * sizeof(float));
	if (t_rows && t_rows->buffer) {
		if ((int)st.tokens.size() < n_end)
			die("the PLE layer needs the token ids");
		std::vector<int32_t> rows;
		ple_rows(hp, st.tokens, T, rows);
		ggml_backend_tensor_set(t_rows, rows.data(), 0, rows.size() * sizeof(int32_t));
	}

	mem_ns = pad_ns = 0;
	pad_point();			// building the graph, on the emulated CPU
	const uint64_t t1 = mono_ns();
	compute(gf);
	build_ns = t1 - t0;
	compute_ns = mono_ns() - t1;

	for (const auto &[name, t] : named) {
		if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t))
			die("probe %s is not contiguous f32", name.c_str());
		Probe p{ name, { t->ne[0], t->ne[1], t->ne[2], t->ne[3] }, std::vector<float>(ggml_nelements(t)) };
		ggml_backend_tensor_get(t, p.data.data(), 0, ggml_nbytes(t));
		out_probes.push_back(std::move(p));
	}
	std::vector<float> &dst = head ? out.logits : out.hidden;
	dst.resize(ggml_nelements(t_out));
	ggml_backend_tensor_get(t_out, dst.data(), 0, ggml_nbytes(t_out));
	const uint64_t tp = mono_ns();	// reading the results back
	pad_point();
	build_ns += mono_ns() - tp;
	st.n_past += T;
	ggml_free(ctx);
}

// ---------------------------------------------------------------- split layers

namespace {

// One graph of a split step: inputs from host memory (set once allocated), outputs read back.
struct SegRun {
	Runner &r;
	ggml_context *ctx = nullptr;
	ggml_cgraph *gf = nullptr;
	std::vector<std::pair<ggml_tensor *, const void *>> ins;
	std::vector<ggml_tensor *> outs, stores;
	uint64_t t0 = 0;

	explicit SegRun(Runner &r_) : r(r_) {}

	void begin()
	{
		t0 = mono_ns();
		const size_t n_nodes = 4096;
		const size_t need = ggml_tensor_overhead() * n_nodes + ggml_graph_overhead_custom(n_nodes, false);
		if (r.seg_mem.size() < need)
			r.seg_mem.resize(need);
		ggml_init_params ip = { need, r.seg_mem.data(), true };
		ctx = ggml_init(ip);
		gf = ggml_new_graph_custom(ctx, n_nodes, false);
		ins.clear();
		outs.clear();
		stores.clear();
	}

	ggml_tensor *in(ggml_type t, int64_t n0, int64_t n1, int64_t n2, const void *data)
	{
		ggml_tensor *x = ggml_new_tensor_3d(ctx, t, n0, n1, n2);
		ggml_set_input(x);
		ins.push_back({ x, data });
		return x;
	}

	// an output to read back; a view gets a copy (the allocator does not keep a view's source)
	ggml_tensor *out(ggml_tensor *t)
	{
		if (t->view_src)
			t = ggml_cont(ctx, t);
		ggml_set_output(t);
		outs.push_back(t);
		return t;
	}

	void compute(const QsaIn *qi)
	{
		for (ggml_tensor *t : outs)
			ggml_build_forward_expand(gf, t);
		for (ggml_tensor *t : stores)
			ggml_build_forward_expand(gf, t);
		if (!ggml_gallocr_alloc_graph(r.ga, gf))
			die("cannot allocate the compute graph");
		for (auto &[t, data] : ins)
			if (t->buffer)
				ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
		if (qi)
			qi->set();
		r.pad_point();		// building the graph and the host's work since the last graph
		const uint64_t t1 = mono_ns();
		r.compute(gf);
		r.build_ns += t1 - t0;
		r.compute_ns += mono_ns() - t1;
		r.graphs++;
	}

	template <class V> void get(ggml_tensor *t, V &v)
	{
		v.resize(ggml_nbytes(t) / sizeof(v[0]));
		ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
	}

	void end() { ggml_free(ctx); }
};

} // namespace

// A layer in three graphs, cut where the partial results are summed (the design notes,
// section 4): A, the mixer's mix and this node's heads of the mixer -> its part, summed; B, the
// residual combine, the FFN's mix and the router -> the experts, read back; C, this node's experts
// and rows of the shared expert -> its part, summed. The FFN's combine opens the next layer's A
// (or the last graph, with the head). With P = 1 these are the ops of step(), in the same order.
void Runner::step_split(State &st, const StepIn &in, StepOut &out, Exchange &ex)
{
	const Hparams &hp = m.hl;
	const int T = in.T, n_past = st.n_past, n_end = n_past + T, n_kv = kv_cells(st, n_end);
	const bool head = m.has_head && !in.skip_head;
	const int E = hp.n_embd, HC = hp.hc, U = hp.n_used;
	if (T <= 0 || T > UBATCH)
		die("a step of %d tokens: 1 to %d", T, UBATCH);
	if (!m.has_layers())
		die("this node has no layers");
	if (n_end > st.n_ctx)
		die("context %d exceeds %d", n_end, st.n_ctx);
	if (m.has_embd && !in.tokens)
		die("the first nodes need the token ids");
	if (!m.has_embd && !in.hidden)
		die("this node needs the hidden state of the node before");
	build_ns = compute_ns = wait_ns = mem_ns = pad_ns = 0;
	graphs = 0;

	const std::vector<int32_t> pos = rope_positions(n_past, T);
	std::vector<ggml_fp16_t> mask;		// causal, if a layer attends without an indexer
	for (int il = m.first; il <= m.last; il++)
		if (!hp.is_recurrent(il) && !hp.is_qsa(il) && mask.empty())
			mask = causal_mask(n_past, T, n_kv);
	if (in.tokens)
		st.tokens.insert(st.tokens.end(), in.tokens, in.tokens + T);
	std::vector<int32_t> rows;		// PLE n-grams
	for (int il = m.first; il <= m.last; il++)
		if (hp.is_ple(il)) {
			if ((int)st.tokens.size() < n_end)
				die("the PLE layer needs the token ids");
			ple_rows(hp, st.tokens, T, rows);
		}

	std::vector<float> res, cur, inject, x, finj, wts;
	std::vector<int32_t> sel, lid;
	std::vector<float> lw;
	if (!m.has_embd)
		res.assign(in.hidden, in.hidden + (size_t)E * HC * T);
	SegRun sr(*this);
	bool pending = false;			// res, cur and finj wait for the FFN's combine
	auto residual = [&](G &g) {		// the residual stream entering a graph
		ggml_tensor *r = sr.in(GGML_TYPE_F32, E, HC, T, res.data());
		if (pending)
			r = g.hc_combine(r, sr.in(GGML_TYPE_F32, E, T, 1, cur.data()), sr.in(GGML_TYPE_F32, HC, T, 1, finj.data()));
		return r;
	};
	auto timed_sum = [&](int il, int k, std::vector<float> &v) {
		const uint64_t t = mono_ns();
		pad_point();		// reading the part back, before it goes out
		const uint64_t t2 = mono_ns();
		build_ns += t2 - t;
		ex.sum(il, k, v);
		wait_ns += mono_ns() - t2;
	};

	for (int il = m.first; il <= m.last; il++) {
		const LayerW &l = m.L[il];
		// A
		sr.begin();
		G g{ sr.ctx, hp, T, nullptr };
		ggml_tensor *r;
		if (il == m.first && m.has_embd) {
			ggml_tensor *e = ggml_get_rows(sr.ctx, m.tok_embd, sr.in(GGML_TYPE_I32, T, 1, 1, in.tokens));
			r = ggml_repeat_4d(sr.ctx, ggml_reshape_3d(sr.ctx, e, E, 1, T), E, HC, T, 1);
		} else
			r = residual(g);
		if (hp.is_ple(il))
			r = g.ple(l, st, m.ple_table, sr.in(GGML_TYPE_I32, hp.ple_heads * T, 1, 1, rows.data()), r, sr.stores);
		G::Mix am = g.hc_mix(r, l.hc_attn_norm, l.hc_attn_down_inject, l.hc_attn_up, true, true);
		QsaIn qi;
		const bool qsa = hp.is_qsa(il);
		if (qsa)
			qi.build(sr.ctx, hp, n_past, T, n_kv);
		ggml_tensor *c;
		if (hp.is_recurrent(il))
			c = g.deltanet(l, st, il, am.cur, sr.stores);
		else
			c = g.attention(sr.gf, l, st, il, am.cur, sr.in(GGML_TYPE_I32, 4 * T, 1, 1, pos.data()),
					mask.empty() ? nullptr : sr.in(GGML_TYPE_F16, n_kv, T, 1, mask.data()), n_past, n_kv, qi);
		ggml_tensor *o_r = sr.out(r), *o_inj = sr.out(am.inject), *o_c = sr.out(c);
		sr.compute(qsa ? &qi : nullptr);
		sr.get(o_r, res);
		sr.get(o_inj, inject);
		sr.get(o_c, cur);
		sr.end();
		pending = false;
		timed_sum(il, 0, cur);

		// B
		sr.begin();
		G gb{ sr.ctx, hp, T, nullptr };
		ggml_tensor *rb = gb.hc_combine(sr.in(GGML_TYPE_F32, E, HC, T, res.data()), sr.in(GGML_TYPE_F32, E, T, 1, cur.data()),
						sr.in(GGML_TYPE_F32, HC, T, 1, inject.data()));
		G::Mix fm = gb.hc_mix(rb, l.hc_ffn_norm, l.hc_ffn_down_inject, l.hc_ffn_up, true, true, il);
		G::Route rt = gb.route(l, fm.cur, il);
		ggml_tensor *o_rb = sr.out(rb), *o_x = sr.out(fm.cur), *o_fi = sr.out(fm.inject), *o_sel = sr.out(rt.sel),
			    *o_w = sr.out(rt.wts);
		sr.compute(nullptr);
		sr.get(o_rb, res);
		sr.get(o_x, x);
		sr.get(o_fi, finj);
		sr.get(o_sel, sel);
		sr.get(o_w, wts);
		sr.end();
		routes.resize(hp.n_layer);
		routes[il] = sel;

		// this node's experts, in each token's order; as many per token as the most any token has
		// (the rest: experts it does not use, with weight 0, which add nothing)
		int mx = 0;
		for (int t = 0; t < T; t++) {
			int n = 0;
			for (int k = 0; k < U; k++)
				n += sel[t * U + k] >= m.e_lo && sel[t * U + k] < m.e_lo + m.n_exp;
			mx = std::max(mx, n);
		}
		lid.assign((size_t)mx * T, 0);
		lw.assign((size_t)mx * T, 0.0f);
		for (int t = 0; t < T; t++) {
			int j = 0;
			for (int k = 0; k < U; k++) {
				const int32_t e = sel[t * U + k];
				if (e >= m.e_lo && e < m.e_lo + m.n_exp) {
					lid[(size_t)t * mx + j] = e - (int32_t)m.e_lo;
					lw[(size_t)t * mx + j] = wts[t * U + k];
					j++;
				}
			}
			for (int32_t pad = 0; j < mx; pad++) {	// padding: experts this token does not use
				bool used = false;
				for (int i = 0; i < j; i++)
					used = used || lid[(size_t)t * mx + i] == pad;
				if (!used)
					lid[(size_t)t * mx + j++] = pad;
			}
		}

		// C
		sr.begin();
		G gc{ sr.ctx, hp, T, nullptr };
		ggml_tensor *xi = sr.in(GGML_TYPE_F32, E, T, 1, x.data()), *o = nullptr;
		if (mx > 0)
			o = gc.experts(l, xi, sr.in(GGML_TYPE_I32, mx, T, 1, lid.data()), sr.in(GGML_TYPE_F32, 1, mx, T, lw.data()), il);
		if (l.up_sh)
			o = o ? ggml_add(sr.ctx, o, gc.shared(l, xi, il)) : gc.shared(l, xi, il);
		if (o) {
			ggml_tensor *o_o = sr.out(o);
			sr.compute(nullptr);
			sr.get(o_o, cur);
		} else
			cur.assign((size_t)E * T, 0.0f);
		sr.end();
		timed_sum(il, 1, cur);
		pending = true;
	}

	// the last combine, then the head (this node's rows) or the hidden state for the next nodes
	sr.begin();
	G gh{ sr.ctx, hp, T, nullptr };
	ggml_tensor *r = residual(gh);
	ggml_tensor *o_res = sr.out(r), *t_out = head ? sr.out(head_graph(gh, m, r, in.all_logits)) : nullptr;
	sr.compute(nullptr);
	sr.get(o_res, out.hidden);
	if (head)
		sr.get(t_out, out.logits);
	sr.end();
	state_hash = 1469598103934665603ull;	// FNV-1a over the words of the hidden state: equal on the
	for (float f : out.hidden) {		// nodes of a split layer
		uint32_t w;
		memcpy(&w, &f, sizeof(w));
		state_hash = (state_hash ^ w) * 1099511628211ull;
	}
	if (head)
		out.hidden.clear();
	const uint64_t tp = mono_ns();	// reading the results back
	pad_point();
	build_ns += mono_ns() - tp;
	st.n_past += T;
}

int greedy(const float *logits, int n_vocab)
{
	int best = 0;
	for (int i = 1; i < n_vocab; i++)
		if (logits[i] > logits[best])
			best = i;
	return best;
}

void Runner::head(const float *hidden, int T, StepOut &out)
{
	const Hparams &hp = m.hp;
	if (!m.has_head || m.has_layers())
		die("Runner::head is for a node with only rows of the head");
	const uint64_t t0 = mono_ns();
	ggml_init_params ip = { ggml_tensor_overhead() * 256 + ggml_graph_overhead(), nullptr, true };
	ggml_context *ctx = ggml_init(ip);
	ggml_cgraph *gf = ggml_new_graph(ctx);
	G g{ ctx, hp, T, nullptr };
	ggml_tensor *t_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hp.n_embd, hp.hc, T);
	ggml_set_input(t_in);
	ggml_tensor *t_out = head_graph(g, m, t_in, false);
	ggml_set_output(t_out);
	ggml_build_forward_expand(gf, t_out);
	if (!ggml_gallocr_alloc_graph(ga, gf))
		die("cannot allocate the compute graph");
	ggml_backend_tensor_set(t_in, hidden, 0, (size_t)hp.n_embd * hp.hc * T * sizeof(float));
	mem_ns = pad_ns = 0;
	pad_point();
	const uint64_t t1 = mono_ns();
	compute(gf);
	build_ns = t1 - t0;
	compute_ns = mono_ns() - t1;
	out.logits.resize(ggml_nelements(t_out));
	ggml_backend_tensor_get(t_out, out.logits.data(), 0, ggml_nbytes(t_out));
	const uint64_t tp = mono_ns();
	pad_point();
	build_ns += mono_ns() - tp;
	ggml_free(ctx);
}
