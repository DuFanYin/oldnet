// Tests of what a layout's layers cost (model/costs/layer_costs.h): the division of the layers among stages, the graphs a node keeps.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <sys/wait.h>
#include <tuple>
#include <unistd.h>
#include <vector>

#include "tests/model/harness.h"
#include "device/clock.h"
#include "model/run/pad.h"
#include "ggml-cpu.h"
#include "model/costs/layer_costs.h"
#include "model/run/graph_cache.h"
#include "model/run/runner.h"
#include "model/step/graph.h"
#include "model/step/inputs.h"
#include "model/step/stage_plan.h"
#include "model/tables.h"

using namespace model;

// made-up costs of L layers (MiB-ish numbers, some alike so that divisions tie), the PLE layer 1 (an all-reduce more
// than the rest's two, 7.5 ms of them against 6.25), a memory that reads a byte a ms, so that a stage's reads weigh in
// its pace as its all-reduces do; a node's rows of the head, the head's mix heavy to hold and light to read; each layer's graphs
// (one shape of one count of QSA blocks), a chunk's rest growing with its layer, so that a stage's grow with its layers
static ModelCosts made_up(int L, unsigned seed)
{
	ModelCosts c;
	c.layer.resize(L);
	for (int il = 0; il < L; il++) {
		seed = seed * 1103515245u + 12345u;
		ModelCosts::CostItem &p = c.layer[il];
		p.held = 10 + (seed >> 16) % 4 * 5;
		p.read = p.held / 2 + (seed >> 20) % 3;
		p.kv_cache = (seed >> 24) % 2;
		p.load.read = (seed >> 26) % 3;
		p.allreduce_ms = il == 1 ? 7.5 : 6.25;
	}
	c.speeds.gbs = 1e-6;
	c.tokens = 2;
	c.graph_meta = 11;
	c.head_rows.held = 4;
	c.head_rows.read = 4;
	c.head_mix.held = 22;
	c.head_mix.read = 6;
	c.ple_layers = { 1 };
	c.embd_table = 100;
	c.ple_table = 1000;
	// a chunk's (k 0) and a decode step's (1): layer il's opening graph as a stage's first, as another, its rest; the
	// last graph without and with the head (each one graph: kept, in the scratch)
	GraphTable t;
	t.carry = 1;
	for (int k = 0; k < 2; k++) {
		StepGraphs sg;
		sg.layer.resize(L);
		for (int il = 0; il < L; il++) {
			sg.layer[il].open_first.graph(k ? 2 : 5, k ? 1 : 3);
			sg.layer[il].open_inner.graph(k ? 1 : 4, k ? 1 : 2);
			sg.layer[il].rest.graph(k ? 3 : 6 + il, k ? 2 : 4 + il);
		}
		sg.last[0].graph(k ? 1 : 2, 1);
		sg.last[1].graph(k ? 2 : 3, 1);
		t.split[k] = { { sg } };
	}
	c.graphs = { t };
	return c;
}

// Against every division of L layers into G stages, with a node's memory none, one that only the lightest fit,
// more, and less than any: of those whose heaviest node fits it (with none given or none fitting, of the
// lightest), the slowest stage's pace (its read of a chunk's token and the all-reduces its layers' steps wait at, ns) as fast as any, then the stage that reads
// most of a chunk (the head's rows and mix left out) as light as any of those, then the heaviest node as light as any, then the
// least sum of those reads' squares, and of the divisions that do all four, the one whose last stage begins
// earliest (then the stage before it, ...)
TEST(divide_layers)
{
	const MemoryOverhead b = { 3, 4, 7, 9 };
	int faster = 0;	// divisions given a memory not the lightest
	for (unsigned seed = 1; seed <= 6; seed++)
		for (int L = 1; L <= 9; L++) {
			const ModelCosts c = made_up(L, seed);
			for (int G = 1; G <= L; G++) {
				// every division's (pace, most read, peak, sum of squares, the stages' first layers from the
				// last back)
				using Division = std::tuple<uint64_t, uint64_t, uint64_t, uint64_t, std::vector<int>>;
				std::vector<Division> all;
				std::vector<int> first = { 0 };
				std::function<void(int)> go = [&](int a) {
					if ((int)first.size() == G) {
						first.push_back(L);
						uint64_t pace = 0, most = 0, peak = 0, sq = 0;
						for (int k = 0; k < G; k++) {
							const StageCost s = stage_cost(c, first[k], first[k + 1]);
							const uint64_t read = s.read - c.head_rows.read - (k == G - 1 ? c.head_mix.read : 0);
							double ms = read_ms(c.speeds, read);
							for (int il = first[k]; il < first[k + 1]; il++)
								ms += c.layer[il].allreduce_ms;
							pace = std::max(pace, (uint64_t)std::llround(ms * 1e6));
							most = std::max(most, read);
							peak = std::max(peak, node_peak(s, b));
							sq += read * read;
						}
						all.emplace_back(pace, most, peak, sq, std::vector<int>(first.rbegin() + 1, first.rend()));
						first.pop_back();
						return;
					}
					for (int x = a + 1; x <= L - (G - (int)first.size()); x++) {
						first.push_back(x);
						go(x);
						first.pop_back();
					}
				};
				go(0);
				uint64_t lightest = ~0ull;
				for (const Division &d : all)
					lightest = std::min(lightest, std::get<2>(d));
				for (uint64_t memory : { (uint64_t)0, lightest, lightest + 15, lightest + 60, lightest - 1 }) {
					const uint64_t fit = memory && lightest <= memory ? memory : lightest;
					std::optional<Division> best;
					for (const Division &d : all)
						if (std::get<2>(d) <= fit && (!best || d < *best))
							best = d;
					const Stages st = divide_layers(c, G, b, memory);
					std::vector<int> back(st.first.rbegin() + 1, st.first.rend());
					CHECK(st.G() == G && st.begin(0) == 0 && st.end(G - 1) == L);
					CHECK(back == std::get<4>(*best));
					faster += memory > lightest && std::get<2>(*best) > lightest;
				}
			}
		}
	CHECK(faster > 0);	// the memory does choose faster divisions, not only the lightest
	// a stage holds the tables of its layers (in its storage), which it reads no more of a token; every stage its rows
	// of the head, the last the head's mix
	const ModelCosts c = made_up(4, 7);
	const StageCost s0 = stage_cost(c, 0, 1), s1 = stage_cost(c, 1, 3), s2 = stage_cost(c, 3, 4);
	CHECK(s0.tables == 100 && s1.tables == 1000 && s2.tables == 0);
	CHECK(s0.held == c.layer[0].held + 4 && s0.read == c.layer[0].read + 4);
	CHECK(s1.read == c.layer[1].read + c.layer[2].read + 4 && s1.held == c.layer[1].held + c.layer[2].held + 4);
	CHECK(s2.held == c.layer[3].held + 22 + 4 && s2.read == c.layer[3].read + 6 + 4 && s2.layers == 1);
	// a step's scratch: the graphs' metadata, the largest graph's buffer built in the scratch and the largest kept (one
	// refused), of either kind (a chunk's rest of the stage's last layer), the CarryBuffer; the graphs kept, the more of a
	// kind's (a chunk's: the opening graph, each layer's rest, the next layers' openings, the last graph, and on the
	// last stage the last graph with the head too)
	CHECK(s0.scratch == 11 + 4 + 6 + 1 && s1.scratch == 11 + 6 + 8 + 1 && s2.scratch == 11 + 7 + 9 + 1);
	CHECK(s0.graphs_need == 5 + 6 + 2 && s1.graphs_need == 5 + 7 + 4 + 8 + 2 && s2.graphs_need == 5 + 9 + 2 + 3);
	// a node's peak: the larger of running (weights, state, per layer, on the PLE layer's stage its own all-reduce's
	// values, scratch, graphs kept, besides) and loading (weights, the loader's buffers, besides), each with the page
	// tables of what it maps
	const uint64_t loading = s1.held + s1.load.bytes() + (4u << 20);
	const uint64_t running = s1.held + s1.kv_caches + 2 * 3 + 5 + s1.scratch + s1.graphs + 7;
	CHECK(s1.graphs > 0 && s1.graphs == s1.graphs_need && s1.ple && !s0.ple && !s2.ple);
	CHECK(node_peak(s1, { 3, 5, 7, 4u << 20 }) == loading + page_tables(loading));
	CHECK(node_peak(s1, { 3, 5, 7, 0 }) == running + page_tables(running));
	const uint64_t running2 = s2.held + s2.kv_caches + 3 + s2.scratch + s2.graphs + 7;
	CHECK(node_peak(s2, { 3, 5, 7, 0 }) == std::max(running2 + page_tables(running2),
						     s2.held + s2.load.bytes() + page_tables(s2.held + s2.load.bytes())));
	CHECK(page_tables(512u << 20) == (1u << 20) + (72u << 10));
}

// The graphs a node keeps (graphs_kept) and a step's scratch (scratch_bytes), at P 2 on a made-up measured table of
// 4 layers, layer 2 an attention layer: of a kind, the most of its shapes, each its counts of QSA blocks completed
// summed (a stage with no attention layer: one shape and count), each a stage's layers' graphs, the first layer's
// opening graph as the stage's first, the last graph without the head but on the last stage, with it there (a
// chunk's both); the more of the two kinds; at most the cap. The scratch: the graphs' metadata, the largest graph
// built in the scratch and the largest kept (one refused) of all of them, the CarryBuffer, the table rows of its stage's
// tables, the head's graph.
TEST(graphs_kept)
{
	ModelCosts c = made_up(4, 7);
	c.P = 2;
	c.tokens = 8;
	c.layer[2].attention = true;
	// a step's graphs: layer il's opening graph as a stage's first f, as another i, its rest r; the last graph
	// without the head l0, with it l1 (each one graph, as kept and in the scratch, of the given scale)
	auto step = [](uint64_t x) {
		StepGraphs sg;
		sg.layer.resize(4);
		for (int il = 0; il < 4; il++) {
			sg.layer[il].open_first.graph(x * (100 + il), x * (10 + il));
			sg.layer[il].open_inner.graph(x * (200 + il), x * (20 + il));
			sg.layer[il].rest.graph(x * (300 + il), x * (30 + il));
		}
		sg.last[0].graph(x * 50, x * 5);
		sg.last[1].graph(x * 70, x * 7);
		return sg;
	};
	GraphTable t;
	t.carry = 9;
	t.split[0] = { { step(4) } };			// a chunk: one shape, one count of blocks
	t.split[1] = { { step(1), step(2) }, { step(5) } };	// a decode step: two shapes, of two counts and one
	c.graphs = { t };
	// layer 2 (attends): a chunk 4 (102 + 302 + 50) = 1816; a decode step the most of (1 + 2) 454 = 1362 and 5 x 454 =
	// 2270
	CHECK(graphs_kept(c, 2, 3) == 2270);
	// layers 0-1 (no attention): one shape and count: a chunk 4 (100 + 300 + 201 + 301 + 50) = 3808, a decode step 952
	CHECK(graphs_kept(c, 0, 2) == 3808);
	// the last stage, layer 3 (no attention): a chunk with and without the head 4 (103 + 303 + 50 + 70), a decode
	// step with it (one shape and count) 476
	CHECK(graphs_kept(c, 3, 4) == 4 * (103 + 303 + 50 + 70));
	// layers 2-3, the last stage with the attention layer: a decode step's second shape 5 (102 + 302 + 203 + 303 + 70)
	CHECK(graphs_kept(c, 2, 4) == 5 * (102 + 302 + 203 + 303 + 70));
	// a group of ranks of more: the most of them
	GraphTable u = t;
	u.split[1][1][0] = step(6);
	c.graphs = { t, u };
	CHECK(graphs_kept(c, 2, 3) == 6 * 454);
	c.graphs = { t };
	// the cap: a stage is charged its need, at most the cap
	CHECK(stage_cost(c, 2, 3).graphs == stage_cost(c, 2, 3).graphs_need);
	c.graph_cap = 1000;
	CHECK(stage_cost(c, 2, 3).graphs_need == 2270 && stage_cost(c, 2, 3).graphs == 1000);
	c.graph_cap = UINT64_MAX;
	// the scratch: 11, the largest built in it of layer 2's (5 x 32) and kept (5 x 302), the CarryBuffer 9
	const uint64_t s2 = scratch_bytes(c, 2, 3);
	CHECK(s2 == 11 + 5 * 32 + 5 * 302 + 9);
	// ... and the table rows of a chunk's tokens, of layer 0's tables and the PLE layer's: their floats, the largest
	// of their raw rows, and the next chunk's read ahead (both tables' raw rows and their ids); the head's graph
	const uint64_t s0 = scratch_bytes(c, 0, 1), s1 = scratch_bytes(c, 1, 2), s01 = scratch_bytes(c, 0, 2);
	c.rows_embd = 3;
	c.rows_raw_embd = 4;
	c.rows_ple = 7;
	c.rows_raw_ple = 2;
	c.rows_ids_embd = 5;
	c.rows_ids_ple = 6;
	CHECK(scratch_bytes(c, 0, 1) == s0 + 8 * (3 + 4 + 4 + 5) && scratch_bytes(c, 1, 2) == s1 + 8 * (7 + 2 + 2 + 6));
	CHECK(scratch_bytes(c, 0, 2) == s01 + 8 * (3 + 7 + 4 + 4 + 5 + 2 + 6) && scratch_bytes(c, 2, 3) == s2);
	c.head_graph = 50;	// the graph of its rows of the head, on every stage
	CHECK(scratch_bytes(c, 2, 3) == s2 + 50 && scratch_bytes(c, 0, 1) == s0 + 8 * (3 + 4 + 4 + 5) + 50);
}
