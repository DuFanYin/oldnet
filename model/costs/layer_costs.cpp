#include "model/costs/layer_costs.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>

#include "model/kv_cache.h"
#include "model/run/runner.h"
#include "model/step/stage_plan.h"
#include "model/tables.h"
#include "ggml.h"

namespace model {

ModelCosts model_costs(const GgufModel &g, int P, int S, int n_ctx, int tokens, const Speeds &v)
{
	Hparams hp;
	hp.load(g);
	ModelCosts c;
	c.P = P;
	c.n_ctx = n_ctx;
	c.tokens = std::max(tokens, 1);
	c.speeds = v;
	c.splits = choose_splits(g, P, v);
	const Hparams hl = model_shard(hp, ShardSpec{ 0, -1, 0, -1, P, 0, c.splits }).shard_hparams;
	// the all-reduces' values a token: of a layer's kinds (the PLE layer's own apart, with its products split), as the
	// plan of all the layers has them, and what a chunk step of each layer waits at them
	const StagePlan plan = stage_plan(hp, P, c.splits, 0, hp.n_layer - 1, true);
	bool seen[(int)SubgraphKind::last] = {};
	for (const Subgraph &p : plan.subgraphs) {
		if (!p.ar || seen[(int)p.kind])
			continue;
		seen[(int)p.kind] = true;
		const uint64_t b = (uint64_t)p.ar->value(P) * sizeof(float);
		c.sum_most_token = std::max(c.sum_most_token, b);
		(p.kind == SubgraphKind::ple ? c.ple_sum_token : c.sums_token) += b;
		c.allreduces_layer += p.kind != SubgraphKind::ple;
		c.partial_most_token = std::max(c.partial_most_token, (uint64_t)p.ar->partial() * sizeof(float));
		if (p.kind == SubgraphKind::mixer)
			c.sum_token = b;
	}
	c.hand_token = (uint64_t)handed_floats(hp, P) * sizeof(float);
	c.handoff_token = P > 1 ? (uint64_t)hp.n_embd * sizeof(float) : 0;
	c.embd_token = (uint64_t)hp.n_embd * sizeof(float);
	c.graph_meta = graph_meta_bytes();
	c.layer.assign(hp.n_layer, {});
	c.ple_layers = hp.ple_layers;
	if (S < P || S % P)
		throw std::runtime_error(std::format("{} shards of {} a stage", S, P));
	{
		const TableInfo e = table_info(g, tab_embd, true), p = table_info(g, tab_ple, true);
		c.rows_embd = (uint64_t)e.row_len * sizeof(float);
		c.rows_raw_embd = e.row_bytes;
		c.rows_ple = (uint64_t)hp.ple_heads * p.row_len * sizeof(float);
		c.rows_raw_ple = (uint64_t)hp.ple_heads * p.row_bytes;
		c.rows_ids_embd = sizeof(int32_t);
		c.rows_ids_ple = (uint64_t)hp.ple_heads * sizeof(int32_t);
	}
	for (int k = 0; k < P; k++) {
		std::vector<ModelCosts::CostItem> on(hp.n_layer);
		ModelCosts::CostItem mix;
		for (const auto &[name, ti] : g.tensors) {
			int il = -1;
			ModelCosts::CostItem *p = sscanf(name.c_str(), "blk.%d.", &il) == 1		      ? &on.at(il)
					      : name.rfind("output", 0) == 0 && name != "output.weight" ? &mix
												      : nullptr;
			if (!p)
				continue;
			const TensorRanges ranges = node_ranges(hp, name, P, c.splits, k, 0, 0);
			const uint64_t b = held_bytes(name, ti, ranges);
			const bool routed = name.find("_exps.") != std::string::npos;
			p->held += b;
			p->experts += routed ? b : 0;
			p->read += routed ? b * hp.n_used / hp.n_expert : b;
			p->load.most(load_buffers(name, ti, ranges, weight_repackable(name) && may_repack(name, ti, ranges)));
		}
		auto most = [](ModelCosts::CostItem &to, const ModelCosts::CostItem &x) {
			to.held = std::max(to.held, x.held);
			to.experts = std::max(to.experts, x.experts);
			to.read = std::max(to.read, x.read);
			to.load.most(x.load);
		};
		for (int il = 0; il < hp.n_layer; il++)
			most(c.layer[il], on[il]);
		most(c.head_mix, mix);
	}
	int64_t rows_most = 0;	// of the S shards' rows of the head
	if (auto out = g.tensors.find("output.weight"); out != g.tensors.end())	// the rows of each of the S shards
		for (int q = 0; q < S; q++) {
			const auto [lo, hi] = head_rows(S, q, hp.n_vocab);
			const TensorRanges ranges = node_ranges(hp, out->first, P, c.splits, 0, lo, hi);
			const uint64_t b = held_bytes(out->first, out->second, ranges);
			c.head_rows.held = std::max(c.head_rows.held, b);
			c.head_rows.read = std::max(c.head_rows.read, b);
			c.head_rows.load.most(load_buffers(out->first, out->second, ranges, weight_repackable(out->first) &&
										  may_repack(out->first, out->second, ranges)));
			rows_most = std::max(rows_most, hi - lo);
		}
	// a request's state: its tensors as KvCache::init makes them, in a buffer of ggml's CPU alignment
	const ggml_init_params ip = { ggml_tensor_overhead() * LayerCache::tensors_most, nullptr, true };
	for (int il = 0; il < hp.n_layer; il++) {
		ggml_context *ctx = ggml_init(ip);
		const LayerCache s = layer_cache(ctx, hl, il, kv_cache_cells(n_ctx));
		for (const ggml_tensor *t : { s.conv, s.ssm, s.k, s.v, s.idx_raw, s.idx_pool, s.ple_hist })
			c.layer[il].kv_cache += t ? GGML_PAD(ggml_nbytes(t), 32) : 0;
		c.layer[il].attention = !hp.is_recurrent(il);
		ggml_free(ctx);
	}
	for (const Subgraph &p : plan.subgraphs)	// a step waits at none with one node a layer
		if (P > 1 && p.ar)
			c.layer[p.il].allreduce_ms += allreduce_ms(v, P, *p.ar, c.tokens);
	auto table = [&](TableId t) {
		auto it = g.tensors.find(table_names[t]);
		return it == g.tensors.end() ? 0 : (uint64_t)it->second.nbytes;
	};
	c.embd_table = table(tab_embd);
	c.ple_table = table(tab_ple);
	// a step's graphs, and the head's rows', as built (graph_sizes.h)
	c.graphs = graph_tables(g, P, c.splits, n_ctx, c.tokens);
	c.head_graph = rows_most > 0 ? head_graph_bytes(g, rows_most) : 0;
	return c;
}

StageCost stage_cost(const ModelCosts &c, int a, int b)
{
	StageCost s;
	s.layers = b - a;
	auto add = [&](const ModelCosts::CostItem &p) {
		s.held += p.held;
		s.experts += p.experts;
		s.read += p.read;
		s.kv_cache += p.kv_cache;
		s.load.most(p.load);
	};
	for (int il = a; il < b; il++)
		add(c.layer[il]);
	add(c.head_rows);
	if (b == c.n_layer())
		add(c.head_mix);
	s.tables = a == 0 ? c.embd_table : 0;
	for (int64_t l : c.ple_layers)
		if (l >= a && l < b) {
			s.tables += c.ple_table;
			s.ple = true;
			break;
		}
	s.scratch = scratch_bytes(c, a, b);
	s.kv_caches = (uint64_t)c.requests * s.kv_cache;
	s.graphs_need = (uint64_t)c.requests * graphs_kept(c, a, b);
	s.graphs = std::min(s.graphs_need, c.graph_cap);
	return s;
}

namespace {

// a stage of layers [a, b)'s graphs of a step of kind k of one shape and count of QSA blocks
GraphTotals stage_graphs(const ModelCosts &c, int k, const StepGraphs &sg, int a, int b)
{
	GraphTotals g;
	for (int il = a; il < b; il++) {
		g.add(il == a ? sg.layer[il].open_first : sg.layer[il].open_inner);
		g.add(sg.layer[il].rest);
	}
	if (b < c.n_layer() || k == 0)	// the last graph without the head: a stage's but the last's, and a chunk's
		g.add(sg.last[0]);
	if (b == c.n_layer())		// ... with it: the last stage's
		g.add(sg.last[1]);
	return g;
}

// One state's graphs of kind k on a node of layers [a, b) by table t, as the cache keeps them: kept, the most a shape's
// take, all its counts of QSA blocks (a stage with no attention layer: of one shape and count); the largest kept and in
// the scratch of all of them
GraphTotals kind_graphs(const ModelCosts &c, const GraphTable &t, int k, int a, int b)
{
	bool attends = false;
	for (int il = a; il < b; il++)
		attends = attends || c.layer[il].attention;
	GraphTotals most;
	for (size_t si = 0; si < (attends ? t.split[k].size() : 1); si++) {
		GraphTotals shape;
		for (size_t vi = 0; vi < (attends ? t.split[k][si].size() : 1); vi++)
			shape.add(stage_graphs(c, k, t.split[k][si][vi], a, b));
		most.kept = std::max(most.kept, shape.kept);
		most.kept_most = std::max(most.kept_most, shape.kept_most);
		most.scratch_most = std::max(most.scratch_most, shape.scratch_most);
	}
	return most;
}

} // namespace

uint64_t graphs_kept(const ModelCosts &c, int a, int b)
{
	uint64_t most = 0;
	for (const GraphTable &t : c.graphs)
		for (int k = 0; k < 2; k++)
			most = std::max(most, kind_graphs(c, t, k, a, b).kept);
	return most;
}

uint64_t scratch_bytes(const ModelCosts &c, int a, int b)
{
	uint64_t graphs = 0;	// the scratch's buffer, a graph refused and the CarryBuffer, of the group of ranks that takes most
	for (const GraphTable &t : c.graphs) {
		uint64_t built = 0, refused = 0;
		for (int k = 0; k < 2; k++) {
			const GraphTotals g = kind_graphs(c, t, k, a, b);
			built = std::max(built, g.scratch_most);
			refused = std::max(refused, g.kept_most);
		}
		graphs = std::max(graphs, built + refused + t.carry);
	}
	bool ple = false;
	for (int64_t l : c.ple_layers)
		ple = ple || (l >= a && l < b);
	// a chunk's rows as floats and as read (one table at a time), and the next chunk's read ahead (both tables as
	// read, with their ids: RowReader's, kept from one step to the next)
	const uint64_t rows = (a == 0 ? c.rows_embd : 0) + (ple ? c.rows_ple : 0),
		       raw = std::max(a == 0 ? c.rows_raw_embd : 0, ple ? c.rows_raw_ple : 0),
		       ahead = (a == 0 ? c.rows_raw_embd + c.rows_ids_embd : 0) + (ple ? c.rows_raw_ple + c.rows_ids_ple : 0);
	return c.graph_meta + graphs + (uint64_t)c.tokens * (rows + raw + ahead) + c.head_graph;
}

uint64_t node_peak(const StageCost &s, const MemoryOverhead &b)
{
	uint64_t running = s.held + s.kv_caches + (uint64_t)s.layers * b.per_layer + (s.ple ? b.ple : 0) + s.scratch + s.graphs + b.running;
	uint64_t loading = s.held + s.load.bytes() + b.loading;
	running += page_tables(running);
	loading += page_tables(loading);
	return std::max(running, loading);
}

Stages divide_layers(const ModelCosts &c, int G, const MemoryOverhead &b, uint64_t memory)
{
	const int L = c.n_layer();
	if (G < 1 || G > L)
		throw std::runtime_error(std::format("{} stages for {} layers", G, L));
	// a stage's measures: its node's peak, its pace at a chunk (ns: the read of what a chunk reads a token, and what
	// its step waits at the all-reduces), what a chunk reads a token (a chunk skips the head: its reads left out)
	enum { peak, pace, read, measures };
	std::vector<std::vector<std::vector<uint64_t>>> m(measures, std::vector<std::vector<uint64_t>>(L + 1, std::vector<uint64_t>(L + 1, 0)));
	for (int a = 0; a < L; a++)
		for (int e = a + 1; e <= L; e++) {
			const StageCost s = stage_cost(c, a, e);
			m[peak][a][e] = node_peak(s, b);
			m[read][a][e] = s.read - c.head_rows.read - (e == L ? c.head_mix.read : 0);
			double ms = read_ms(c.speeds, m[read][a][e]);
			for (int il = a; il < e; il++)
				ms += c.layer[il].allreduce_ms;
			m[pace][a][e] = (uint64_t)std::llround(ms * 1e6);
		}
	using Cost = unsigned __int128;
	constexpr Cost none = ~(Cost)0;
	constexpr uint64_t any = ~(uint64_t)0;
	uint64_t limit[measures] = { any, any, any };
	// best[k][e]: the least, over the divisions of layers [0, e) into k stages whose every stage keeps within the
	// limits, of their stages' measure x summed squared (even) or the most of them; from[k][e]: where its last stage
	// begins (the earliest of those that make it so)
	std::vector<std::vector<int>> from;
	auto search = [&](int x, bool even) {
		std::vector<std::vector<Cost>> best(G + 1, std::vector<Cost>(L + 1, none));
		from.assign(G + 1, std::vector<int>(L + 1, -1));
		best[0][0] = 0;
		for (int k = 1; k <= G; k++)
			for (int e = k; e <= L - (G - k); e++)
				for (int a = k - 1; a < e; a++) {
					bool within = best[k - 1][a] != none;
					for (int y = 0; y < measures; y++)
						within = within && m[y][a][e] <= limit[y];
					if (!within)
						continue;
					const Cost v = even ? best[k - 1][a] + (Cost)m[x][a][e] * m[x][a][e] :
							      std::max(best[k - 1][a], (Cost)m[x][a][e]);
					if (v < best[k][e]) {
						best[k][e] = v;
						from[k][e] = a;
					}
				}
		if (best[G][L] == none)
			throw std::runtime_error(std::format("dividing {} layers in {} stages", L, G));
		return (uint64_t)std::min<Cost>(best[G][L], any);
	};
	// the divisions that fit the memory, or the lightest; of them the fastest at a prompt, then the one whose stage
	// reading most of a chunk reads least, then the lightest, then a chunk's reads as even as they can be
	const uint64_t lightest = search(peak, false);
	limit[peak] = memory && lightest <= memory ? memory : lightest;
	limit[pace] = search(pace, false);
	limit[read] = search(read, false);
	limit[peak] = search(peak, false);
	search(read, true);
	Stages st;
	st.splits = c.splits;
	st.first.assign(G + 1, L);
	for (int k = G, e = L; k > 0; k--)
		e = st.first[k - 1] = from[k][e];
	return st;
}

}	// namespace model
