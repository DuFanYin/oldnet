#include "planning/stage.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace planning {

StageCost stage_cost(const ModelData &c, int a, int b, uint64_t graph_cap)
{
	StageCost s;
	s.layers = b - a;
	auto add = [&](const ModelData::Item &p) {
		s.held += p.held;
		s.experts += p.experts;
		s.read += p.read;
		s.kv_cache += p.kv_cache;
		s.load_read = std::max(s.load_read, p.load_read);
		s.load_gather = std::max(s.load_gather, p.load_gather);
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
	s.graphs_need = graphs_kept(c, a, b);
	s.graphs = std::min(s.graphs_need, graph_cap);
	return s;
}

namespace {

// a stage of layers [a, b)'s graphs of a step of kind k of one shape and count of QSA blocks
GraphTotals stage_graphs(const ModelData &c, int k, const StepGraphs &sg, int a, int b)
{
	GraphTotals g;
	for (int il = a; il < b; il++) {
		g.add(il == a ? sg.layer[il].open_first : sg.layer[il].open_inner);
		g.add(sg.layer[il].rest);
	}
	// the last graph without the head: a stage's but the last's, and a chunk's (a stage that hands on its last all-reduce has
	// none, and one more in its last layer, FFN_MIX, which takes less: model/step/stage_plan.h)
	if (b < c.n_layer() || k == 0)
		g.add(sg.last[0]);
	if (b == c.n_layer())		// ... with it: the last stage's
		g.add(sg.last[1]);
	return g;
}

// One KV cache's graphs of kind k on a node of layers [a, b) by table t, as the cache keeps them: kept, the most a shape's
// take, all its counts of QSA blocks (a stage with no attention layer: of one shape and count); the largest kept and in
// the scratch of all of them
GraphTotals kind_graphs(const ModelData &c, const GraphTable &t, int k, int a, int b)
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

uint64_t graphs_kept(const ModelData &c, int a, int b)
{
	uint64_t most = 0;
	for (const GraphTable &t : c.graphs)
		for (int k = 0; k < 2; k++)
			most = std::max(most, kind_graphs(c, t, k, a, b).kept);
	return most;
}

uint64_t scratch_bytes(const ModelData &c, int a, int b)
{
	uint64_t graphs = 0;	// the scratch's buffer, a graph refused and the carry buffer, of the group of ranks that takes most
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
	// read, with their ids, kept from one step to the next)
	const uint64_t rows = (a == 0 ? c.rows_embd : 0) + (ple ? c.rows_ple : 0),
		       raw = std::max(a == 0 ? c.rows_raw_embd : 0, ple ? c.rows_raw_ple : 0),
		       ahead = (a == 0 ? c.rows_raw_embd + c.rows_ids_embd : 0) + (ple ? c.rows_raw_ple + c.rows_ids_ple : 0);
	return c.graph_meta + graphs + (uint64_t)c.tokens * (rows + raw + ahead) + c.head_graph;
}

uint64_t node_peak(const StageCost &s, const MemoryOverhead &b)
{
	uint64_t running = s.held + s.kv_cache + (uint64_t)s.layers * b.per_layer + (s.ple ? b.ple : 0) + s.scratch + s.graphs + b.running;
	uint64_t loading = s.held + s.load_bytes() + b.loading;
	running += page_tables(running);
	loading += page_tables(loading);
	return std::max(running, loading);
}

double allreduces_ms(const ModelData &c, int il, const Speeds &v)
{
	double ms = 0;
	for (const ModelData::Allreduce &a : c.layer[il].allreduces)
		ms += allreduce_ms(v, c.P, a.own, a.added, c.tokens);
	return ms;
}

std::vector<int> divide_layers(const ModelData &c, int G, const MemoryOverhead &b, const Speeds &v, uint64_t graph_cap, uint64_t memory)
{
	const int L = c.n_layer();
	if (G < 1 || G > L)
		throw std::runtime_error(std::format("{} stages for {} layers", G, L));
	std::vector<double> waits((size_t)L);	// by layer, what a chunk's step waits at its all-reduces
	for (int il = 0; il < L; il++)
		waits[(size_t)il] = allreduces_ms(c, il, v);
	// a stage's measures: its node's peak, its pace at a chunk (ns: the read of what a chunk reads a token, and what
	// its step waits at the all-reduces), what a chunk reads a token (a chunk skips the head: its reads left out)
	enum { peak, pace, read, measures };
	std::vector<std::vector<std::vector<uint64_t>>> m(measures, std::vector<std::vector<uint64_t>>(L + 1, std::vector<uint64_t>(L + 1, 0)));
	for (int a = 0; a < L; a++)
		for (int e = a + 1; e <= L; e++) {
			const StageCost s = stage_cost(c, a, e, graph_cap);
			m[peak][a][e] = node_peak(s, b);
			m[read][a][e] = s.read - c.head_rows.read - (e == L ? c.head_mix.read : 0);
			double ms = read_ms(v, m[read][a][e]);
			for (int il = a; il < e; il++)
				ms += waits[(size_t)il];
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
		for (int g = 1; g <= G; g++)
			for (int e = g; e <= L - (G - g); e++)
				for (int a = g - 1; a < e; a++) {
					bool within = best[g - 1][a] != none;
					for (int y = 0; y < measures; y++)
						within = within && m[y][a][e] <= limit[y];
					if (!within)
						continue;
					const Cost val = even ? best[g - 1][a] + (Cost)m[x][a][e] * m[x][a][e] :
								std::max(best[g - 1][a], (Cost)m[x][a][e]);
					if (val < best[g][e]) {
						best[g][e] = val;
						from[g][e] = a;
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
	std::vector<int> first((size_t)G + 1, L);
	for (int g = G, e = L; g > 0; g--)
		e = first[(size_t)g - 1] = from[g][e];
	return first;
}

}	// namespace planning
