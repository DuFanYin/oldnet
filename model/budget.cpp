#include "model/budget.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>

#include "base/util.h"
#include "model/runner.h"
#include "model/tables.h"
#include "ggml.h"

// a layer's tensors that take the mixer's input and give it per token (graph_a)
static bool mixer_projection(const std::string &name)
{
	for (const char *n : { ".attn_qkv_gate.weight", ".ssm_beta_alpha.weight", ".attn_q.weight", ".attn_k.weight",
			       ".attn_v.weight", ".indexer.q_proj.weight", ".indexer.k_proj.weight" })
		if (name.size() > strlen(n) && name.compare(name.size() - strlen(n), strlen(n), n) == 0)
			return true;
	return false;
}

ModelCosts model_costs(const GgufModel &g, int P, int ctx, int tokens)
{
	Hparams hp;
	hp.load(g);
	const Hparams hl = hp.share(P);
	ModelCosts c;
	c.P = P;
	c.ctx = ctx;
	c.tokens = std::max(tokens, 1);
	c.act_token = 4ull * hp.n_embd * hp.hc * sizeof(float);
	c.sum_token = (uint64_t)hp.n_embd * sizeof(float);
	c.hand_token = (uint64_t)hp.n_embd * hp.hc * sizeof(float);
	c.graph_meta = graph_meta_bytes(P);
	c.layer.assign(hp.n_layer, {});
	c.ple_layers = hp.ple_layers;
	// a step's graphs: a token's experts (each: its gate, up and their product, n_ff each, and its output), the
	// shared expert's rows on the node and the sum, the head's logits, a QSA layer's pooled keys at the longest
	// context (state_cells(ctx) cells, kpool a block, as QsaIn::shape pads them)
	const auto up = g.tensors.find("blk.0.ffn_up_exps.weight");
	const uint64_t n_ff = up == g.tensors.end() ? 0 : (uint64_t)up->second.meta->ne[1];
	c.expert_token = (3 * n_ff + hp.n_embd) * sizeof(float);
	c.shared = g.tensors.count("blk.0.ffn_up_shexp.weight") > 0;
	c.shared_token = ((c.shared ? 3ull * hp.shexp_ff / P : 0) + hp.n_embd) * sizeof(float);
	c.mx_most = std::min(hp.n_used, hp.n_expert / P);
	c.head_token = (uint64_t)((hp.n_vocab + P - 1) / P) * sizeof(float) + c.hand_token;
	c.embd_token = (uint64_t)hp.n_embd * sizeof(float);
	c.kpool = std::max(hp.kpool, 1);
	{
		const uint64_t n_kv = (uint64_t)state_cells(ctx);
		const uint64_t n_pool = std::max<uint64_t>(64, (n_kv / c.kpool + 1 + 63) / 64 * 64);
		c.qsa_fixed = n_pool * ((uint64_t)hp.idx_dim + c.kpool + 1) * sizeof(float);
		c.qsa_token = n_kv * sizeof(ggml_fp16_t) + n_pool * (sizeof(ggml_fp16_t) + 2 * sizeof(float));
		c.mask_token = n_kv * sizeof(ggml_fp16_t);
	}
	c.ple_fixed = 2ull * std::max(hp.ple_conv_k - 1, 0) * hp.hc * hp.n_embd * sizeof(float);
	{
		const TableInfo e = table_info(g, TAB_EMBD, true), p = table_info(g, TAB_PLE, true);
		c.rows_embd = (uint64_t)e.row_len * sizeof(float);
		c.rows_raw_embd = e.row_bytes;
		c.rows_ple = (uint64_t)hp.ple_heads * p.row_len * sizeof(float);
		c.rows_raw_ple = (uint64_t)hp.ple_heads * p.row_bytes;
	}
	for (int k = 0; k < P; k++) {
		const auto [lo, hi] = head_rows(P, k, hp.n_vocab);
		std::vector<ModelCosts::Part> on(hp.n_layer);
		ModelCosts::Part head;
		for (const auto &[name, ti] : g.tensors) {
			int il = -1;
			ModelCosts::Part *p = sscanf(name.c_str(), "blk.%d.", &il) == 1 ? &on.at(il)
					      : name.rfind("output", 0) == 0 ? &head : nullptr;
			if (!p)
				continue;
			const Cut cut = node_cut(hp, name, P, k, lo, hi);
			const uint64_t b = held_bytes(name, ti, cut);
			if (il >= 0 && mixer_projection(name)) {	// its output rows on the node, a float each
				uint64_t rows = (uint64_t)ti.meta->ne[1];
				if (cut.dim == 1) {
					rows = 0;
					for (const auto &[lo_, hi_] : cut.segs)
						rows += (uint64_t)(hi_ - lo_);
				}
				p->mixer_token += rows * sizeof(float);
			}
			const bool routed = name.find("_exps.") != std::string::npos;
			p->held += b;
			p->experts += routed ? b : 0;
			p->read += routed ? b * hp.n_used / hp.n_expert : b;
			p->load.most(load_buffers(name, ti, cut, weight_repackable(name) && may_repack(name, ti, cut)));
		}
		auto most = [](ModelCosts::Part &to, const ModelCosts::Part &x) {
			to.held = std::max(to.held, x.held);
			to.experts = std::max(to.experts, x.experts);
			to.read = std::max(to.read, x.read);
			to.mixer_token = std::max(to.mixer_token, x.mixer_token);
			to.load.most(x.load);
		};
		for (int il = 0; il < hp.n_layer; il++)
			most(c.layer[il], on[il]);
		most(c.head, head);
	}
	// a request's state: its tensors as State::init makes them, in a buffer of ggml's CPU alignment
	const ggml_init_params ip = { ggml_tensor_overhead() * LayerState::MOST, nullptr, true };
	for (int il = 0; il < hp.n_layer; il++) {
		ggml_context *ctx_ = ggml_init(ip);
		const LayerState s = layer_state(ctx_, hl, il, state_cells(ctx));
		for (const ggml_tensor *t : { s.conv, s.ssm, s.k, s.v, s.idx_raw, s.idx_pool, s.ple_hist })
			c.layer[il].state += t ? GGML_PAD(ggml_nbytes(t), 32) : 0;
		for (const ggml_tensor *t : { s.conv, s.ssm })
			c.layer[il].recurrent += t ? GGML_PAD(ggml_nbytes(t), 32) : 0;
		c.layer[il].qsa = hp.is_qsa(il);
		ggml_free(ctx_);
	}
	auto table = [&](TableId t) {
		auto it = g.tensors.find(TABLE_NAMES[t]);
		return it == g.tensors.end() ? 0 : (uint64_t)it->second.nbytes;
	};
	c.embd_table = table(TAB_EMBD);
	c.ple_table = table(TAB_PLE);
	return c;
}

StageCost stage_cost(const ModelCosts &c, int a, int b)
{
	StageCost s;
	s.layers = b - a;
	auto add = [&](const ModelCosts::Part &p) {
		s.held += p.held;
		s.experts += p.experts;
		s.read += p.read;
		s.state += p.state;
		s.load.most(p.load);
	};
	for (int il = a; il < b; il++)
		add(c.layer[il]);
	if (b == c.n_layer())
		add(c.head);
	s.tables = a == 0 ? c.embd_table : 0;
	for (int64_t l : c.ple_layers)
		if (l >= a && l < b) {
			s.tables += c.ple_table;
			break;
		}
	s.scratch = scratch_bytes(c, a, b);
	s.graphs_need = graphs_kept(c, a, b);
	s.graphs = std::min(s.graphs_need, c.graph_cap);
	return s;
}

static bool is_ple(const ModelCosts &c, int il)
{
	return std::find(c.ple_layers.begin(), c.ple_layers.end(), (int64_t)il) != c.ple_layers.end();
}

uint64_t graph_a(const ModelCosts &c, int il, int T)
{
	const ModelCosts::Part &l = c.layer[il];
	uint64_t b = (uint64_t)T * (c.act_token + l.mixer_token);
	if (l.recurrent)
		b += l.recurrent;
	else if (l.qsa)
		b += c.qsa_fixed + (uint64_t)T * c.qsa_token;
	else
		b += (uint64_t)T * c.mask_token;
	if (is_ple(c, il))
		b += (uint64_t)T * PLE_TOKEN + c.ple_fixed;
	if (il == 0)
		b += (uint64_t)T * c.embd_token;
	return b;
}

uint64_t graph_b(const ModelCosts &c, int T)
{
	return (uint64_t)T * c.act_token;
}

uint64_t graph_c(const ModelCosts &c, int T, int mx)
{
	return (uint64_t)T * ((uint64_t)mx * c.expert_token + c.shared_token);
}

uint64_t graph_last(const ModelCosts &c, int T, bool head)
{
	return (uint64_t)T * (c.hand_token + c.sum_token) + (head ? c.head_token : 0);
}

uint64_t graph_whole(const ModelCosts &c, int a, int b, int T, bool head)
{
	uint64_t most = std::max({ graph_b(c, T), graph_c(c, T, c.mx_most), graph_last(c, T, head) });
	for (int il = a; il < b; il++)
		most = std::max(most, graph_a(c, il, T));
	return most + (uint64_t)T * c.act_token;	// the residual stream going on through the layers beside
}

// the kinds of step a node keeps graphs of: a prompt's chunks, decode steps
static int kind_tokens(const ModelCosts &c, int kind)
{
	return kind == 0 ? c.tokens : 1;
}

uint64_t graphs_kept(const ModelCosts &c, int a, int b)
{
	bool attends = false;
	for (int il = a; il < b; il++)
		attends = attends || !c.layer[il].recurrent;
	const bool last = b == c.n_layer();
	uint64_t most = 0;
	for (int kind = 0; kind < 2; kind++) {
		const int T = kind_tokens(c, kind);
		// a step's graphs are keyed by the QSA blocks it completes (graph_cache.h, GraphKey::n_new)
		const uint64_t blocks = attends && c.kpool > 1 && T % c.kpool != 0 ? 2 : 1;
		uint64_t g = 0;
		// on the last stage the head: a decode step's with it, a chunk's with and without it
		const int heads = last && kind == 0 ? 2 : 1;
		for (int h = 0; h < heads; h++) {
			const bool head = last && (kind == 1 || h == 1);
			if (c.P == 1)
				g += graph_whole(c, a, b, T, head) + (uint64_t)(b - a) * (KEPT_META_A + 2 * KEPT_META) + KEPT_META;
			else
				g += graph_last(c, T, head) + KEPT_META;
		}
		if (c.P > 1)
			for (int il = a; il < b; il++) {
				g += graph_a(c, il, T) + KEPT_META_A + graph_b(c, T) + KEPT_META;
				for (int mx = c.shared ? 0 : 1; mx <= c.mx_most; mx++)
					g += graph_c(c, T, mx) + KEPT_META;
			}
		most = std::max(most, blocks * g);
	}
	return most;
}

uint64_t scratch_bytes(const ModelCosts &c, int a, int b)
{
	const bool last = b == c.n_layer();
	uint64_t largest = 0;
	for (int kind = 0; kind < 2; kind++) {
		const int T = kind_tokens(c, kind);
		if (c.P == 1) {
			largest = std::max(largest, graph_whole(c, a, b, T, last));
			continue;
		}
		largest = std::max({ largest, graph_b(c, T), graph_c(c, T, c.mx_most), graph_last(c, T, last) });
		for (int il = a; il < b; il++)
			largest = std::max(largest, graph_a(c, il, T));
	}
	bool ple = false;
	for (int il = a; il < b; il++)
		ple = ple || is_ple(c, il);
	const uint64_t rows = (a == 0 ? c.rows_embd : 0) + (ple ? c.rows_ple : 0),
		       raw = std::max(a == 0 ? c.rows_raw_embd : 0, ple ? c.rows_raw_ple : 0);
	return c.graph_meta + 2 * largest + (uint64_t)c.tokens * (rows + raw);
}

uint64_t node_peak(const StageCost &s, const Besides &b)
{
	uint64_t running = s.held + s.state + (uint64_t)s.layers * b.per_layer + s.scratch + s.graphs + b.running;
	uint64_t loading = s.held + s.load.bytes() + b.loading;
	running += page_tables(running);
	loading += page_tables(loading);
	return std::max(running, loading);
}

Stages divide_layers(const ModelCosts &c, int G, const Besides &b)
{
	const int L = c.n_layer();
	if (G < 1 || G > L)
		die("%d stages for %d layers", G, L);
	std::vector<std::vector<uint64_t>> peak(L + 1, std::vector<uint64_t>(L + 1, 0)), read = peak;
	for (int a = 0; a < L; a++)
		for (int e = a + 1; e <= L; e++) {
			const StageCost s = stage_cost(c, a, e);
			peak[a][e] = node_peak(s, b);
			read[a][e] = s.read;
		}
	using Cost = unsigned __int128;
	constexpr Cost NONE = ~(Cost)0;
	// best[k][e]: the least, over the divisions of layers [0, e) into k stages whose every stage keeps within the
	// limits, of their stages' cost added (add) or the most of them; from[k][e]: where its last stage begins (the
	// earliest of those that make it so)
	std::vector<std::vector<int>> from;
	auto search = [&](auto cost, bool add, uint64_t peak_most, uint64_t read_most) {
		std::vector<std::vector<Cost>> best(G + 1, std::vector<Cost>(L + 1, NONE));
		from.assign(G + 1, std::vector<int>(L + 1, -1));
		best[0][0] = 0;
		for (int k = 1; k <= G; k++)
			for (int e = k; e <= L - (G - k); e++)
				for (int a = k - 1; a < e; a++) {
					if (best[k - 1][a] == NONE || peak[a][e] > peak_most || read[a][e] > read_most)
						continue;
					const Cost x = cost(a, e), v = add ? best[k - 1][a] + x : std::max(best[k - 1][a], x);
					if (v < best[k][e]) {
						best[k][e] = v;
						from[k][e] = a;
					}
				}
		if (best[G][L] == NONE)
			die("dividing %d layers in %d stages", L, G);
		return (uint64_t)std::min<Cost>(best[G][L], ~(uint64_t)0);
	};
	constexpr uint64_t ANY = ~(uint64_t)0;
	// the heaviest node; then the stage reading most a token; then the reads as even as they can be (the least sum
	// of their squares)
	const uint64_t lightest = search([&](int a, int e) { return (Cost)peak[a][e]; }, false, ANY, ANY);
	const uint64_t fastest = search([&](int a, int e) { return (Cost)read[a][e]; }, false, lightest, ANY);
	search([&](int a, int e) { return (Cost)read[a][e] * read[a][e]; }, true, lightest, fastest);
	Stages st;
	st.first.assign(G + 1, L);
	for (int k = G, e = L; k > 0; k--)
		e = st.first[k - 1] = from[k][e];
	return st;
}
