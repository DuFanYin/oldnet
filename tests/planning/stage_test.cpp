// Tests of what a node of a stage holds, of the division of the layers, and of the graphs a node keeps
// (planning/stage.h).
#include <algorithm>
#include <cmath>
#include <functional>
#include <optional>
#include <tuple>
#include <vector>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "planning/stage.h"
#include "tests/check.h"
#include "tests/planning/harness.h"

using namespace planning;

// A snapshot is the 8 bytes that its storage puts first, the saved state's eight numbers and a token a position, and
// of each of the stage's layers what its KV cache has at any position and what a position adds to it.
TEST(stage_snapshot_is_what_its_layers_save_and_grows_with_the_positions)
{
	ModelData data = make_made_up_data(3, 1);
	data.layer[0].kv_saved = 100;
	data.layer[1].kv_saved = 20;
	data.layer[1].kv_saved_position = 7;
	data.layer[2].kv_saved = 1000;  // of another stage
	const SnapshotBytes snapshot = snapshot_bytes(stage_cost(data, 0, 2, std::nullopt));
	CHECK_EQ(snapshot.fixed, 8 + 32 + 120);
	CHECK_EQ(snapshot.per_position, 4 + 7);
	CHECK_EQ(snapshot.at(10), 160 + 110);
}

// divide_layers against a search of every division, by the order of preference in its header. The memory given is none,
// one that only the lightest divisions fit, two larger ones, and one that no division fits.
TEST(stage_layers_are_divided_as_a_search_of_every_division_finds)
{
	const MemoryOverhead overhead = { 3, 4, 7, 9 };
	const Speeds speeds = slow_speeds();
	int faster = 0;  // times that more memory led to a heavier division than the lightest
	for (unsigned seed = 1; seed <= 6; seed++)
		for (int layer_count = 1; layer_count <= 9; layer_count++) {
			const ModelData data = make_made_up_data(layer_count, seed);
			for (int G = 1; G <= layer_count; G++) {
				// The measures of a division in the order divide_layers compares them: pace, most read,
				// peak, sum of squares, the stages' first layers from the last back.
				using Division = std::tuple<uint64_t, uint64_t, uint64_t, uint64_t, std::vector<int>>;
				std::vector<Division> all;
				std::vector<int> first_layers = { 0 };
				std::function<void(int)> divide_rest = [&](int last_first_layer) {
					if (std::ssize(first_layers) == G) {
						first_layers.push_back(layer_count);
						const common::IndexedVector<int> division(first_layers);
						uint64_t pace = 0, most_read = 0, peak = 0, squares = 0;
						for (int stage = 0; stage < G; stage++) {
							const StageCost cost =
								stage_cost(data, division[stage], division[stage + 1]);
							const uint64_t read = cost.read - data.head_rows.read -
								(stage == G - 1 ? data.head_mix.read : 0);
							double ms = read_ms(speeds, read);
							for (int layer = division[stage]; layer < division[stage + 1];
								layer++)
								ms += allreduces_ms(data, layer, speeds);
							pace = std::max(
								pace, static_cast<uint64_t>(std::llround(ms * 1e6)));
							most_read = std::max(most_read, read);
							peak = std::max(peak, node_peak(cost, overhead));
							squares += read * read;
						}
						all.emplace_back(pace, most_read, peak, squares,
							std::vector<int>(
								first_layers.rbegin() + 1, first_layers.rend()));
						first_layers.pop_back();
						return;
					}
					for (int first_layer = last_first_layer + 1;
						first_layer <= layer_count - (G - std::ssize(first_layers));
						first_layer++) {
						first_layers.push_back(first_layer);
						divide_rest(first_layer);
						first_layers.pop_back();
					}
				};
				divide_rest(0);
				uint64_t lightest = ~0ull;
				for (const Division &division : all)
					lightest = std::min(lightest, std::get<2>(division));
				for (uint64_t memory :
					{ uint64_t{ 0 }, lightest, lightest + 15, lightest + 60, lightest - 1 }) {
					const uint64_t fitting_memory =
						memory && lightest <= memory ? memory : lightest;
					std::optional<Division> best;
					for (const Division &division : all)
						if (std::get<2>(division) <= fitting_memory &&
							(!best || division < *best))
							best = division;
					const common::IndexedVector<int> divided =
						divide_layers(data, G, overhead, speeds, UINT64_MAX, memory);
					const std::vector<int> divided_backwards(
						divided.entries().rbegin() + 1, divided.entries().rend());
					CHECK(divided.size() == G + 1 && divided.front() == 0 &&
						divided.back() == layer_count);
					CHECK(divided_backwards == std::get<4>(*best));
					faster += memory > lightest && std::get<2>(*best) > lightest;
				}
			}
		}
	CHECK(faster > 0);  // the memory does make a difference
	// the PLE layer has three all-reduces, the others two of more than 3 ms each
	CHECK(allreduces_ms(make_made_up_data(4, 7), 1, speeds) > allreduces_ms(make_made_up_data(4, 7), 0, speeds) &&
		allreduces_ms(make_made_up_data(4, 7), 0, speeds) > 6);
	// The tables of a stage are stored, not read into memory. Every stage has its rows of the head, the last one
	// also the head's mix.
	const ModelData data = make_made_up_data(4, 7);
	const StageCost s0 = stage_cost(data, 0, 1), s1 = stage_cost(data, 1, 3), s2 = stage_cost(data, 3, 4);
	CHECK(s0.tables == 100 && s1.tables == 1000 && s2.tables == 0);
	CHECK(s0.weights == data.layer[0].weights + 4 && s0.read == data.layer[0].read + 4);
	CHECK(s1.read == data.layer[1].read + data.layer[2].read + 4 &&
		s1.weights == data.layer[1].weights + data.layer[2].weights + 4);
	CHECK(s2.weights == data.layer[3].weights + 22 + 4 && s2.read == data.layer[3].read + 6 + 4 && s2.layers == 1);
	// scratch: the metadata, the largest graph built, the largest graph refused, the carry buffer. graphs_needed: a
	// chunk's graphs, which take more than a decode step's.
	CHECK(s0.scratch == 11 + 4 + 6 + 1 && s1.scratch == 11 + 6 + 8 + 1 && s2.scratch == 11 + 7 + 9 + 1);
	CHECK(s0.graphs_needed == 5 + 6 + 2 && s1.graphs_needed == 5 + 7 + 4 + 8 + 2 &&
		s2.graphs_needed == 5 + 9 + 2 + 3);
	// The larger of running and loading, each with its page tables: the first check makes loading the larger, the
	// second running.
	const uint64_t loading = s1.weights + s1.load_bytes() + (4u << 20);
	const uint64_t running = s1.weights + s1.kv_cache + 2 * 3 + 5 + s1.scratch + s1.graphs + 7;
	CHECK(s1.graphs > 0 && s1.graphs == s1.graphs_needed && s1.ple && !s0.ple && !s2.ple);
	CHECK(node_peak(s1, { 3, 5, 7, 4u << 20 }) == loading + page_tables(loading));
	CHECK(node_peak(s1, { 3, 5, 7, 0 }) == running + page_tables(running));
	const uint64_t running2 = s2.weights + s2.kv_cache + 3 + s2.scratch + s2.graphs + 7;
	CHECK(node_peak(s2, { 3, 5, 7, 0 }) ==
		std::max(running2 + page_tables(running2),
			s2.weights + s2.load_bytes() + page_tables(s2.weights + s2.load_bytes())));
	CHECK(page_tables(512u << 20) == (1u << 20) + (72u << 10));
}

// graphs_kept and scratch_bytes on a made-up table of 4 layers. Only a stage with the attention layer, layer 2, has
// more than one shape and number of QSA blocks. The graphs kept are those of the shape that takes most, over all its
// numbers of blocks, and of the kind of step that takes more.
TEST(stage_graphs_kept_are_those_of_the_shape_that_takes_most)
{
	ModelData data = make_made_up_data(4, 7);
	data.tokens = 8;
	data.layer[2].attention = true;
	// Each add_graph() is one graph: its bytes kept, and in the scratch. scale multiplies them all.
	auto step_graphs = [](uint64_t scale) {
		StepGraphs step;
		step.layer.resize(4);
		for (int layer = 0; layer < 4; layer++) {
			const uint64_t number = common::narrow<uint64_t>(layer);
			step.layer[layer].open_first.add_graph(scale * (100 + number), scale * (10 + number));
			step.layer[layer].open_inner.add_graph(scale * (200 + number), scale * (20 + number));
			step.layer[layer].rest.add_graph(scale * (300 + number), scale * (30 + number));
		}
		step.last[0].add_graph(scale * 50, scale * 5);
		step.last[1].add_graph(scale * 70, scale * 7);
		return step;
	};
	GraphTable table;
	table.carry = 9;
	table.by_step_kind[0] = { { step_graphs(4) } };  // a chunk: one shape, one number of blocks
	// A decode step: two shapes, with two numbers of blocks and one.
	table.by_step_kind[1] = { { step_graphs(1), step_graphs(2) }, { step_graphs(5) } };
	data.graphs = { table };
	// layer 2, attention: a chunk takes 4 x 454 = 1816, a decode step the larger of (1 + 2) x 454 and 5 x 454 =
	// 2270
	CHECK(graphs_kept(data, 2, 3) == 2270);
	// layers 0-1, no attention: a chunk takes 4 x 952 = 3808, a decode step 952
	CHECK(graphs_kept(data, 0, 2) == 3808);
	// layer 3, the last stage: a chunk has the last graph both without and with the head's input
	CHECK(graphs_kept(data, 3, 4) == 4 * (103 + 303 + 50 + 70));
	// layers 2-3: the second shape of a decode step takes most
	CHECK(graphs_kept(data, 2, 4) == 5 * (102 + 302 + 203 + 303 + 70));
	// the most over the groups of ranks
	GraphTable larger_table = table;
	larger_table.by_step_kind[1][1][0] = step_graphs(6);
	data.graphs = { table, larger_table };
	CHECK(graphs_kept(data, 2, 3) == 6 * 454);
	data.graphs = { table };
	// the budget counts what the graphs need, at most the cap
	CHECK(stage_cost(data, 2, 3).graphs == stage_cost(data, 2, 3).graphs_needed);
	CHECK(stage_cost(data, 2, 3, 1000).graphs_needed == 2270 && stage_cost(data, 2, 3, 1000).graphs == 1000);
	// the metadata, the largest graph built, the largest refused, the carry buffer
	const uint64_t s2 = scratch_bytes(data, 2, 3);
	CHECK(s2 == 11 + 5 * 32 + 5 * 302 + 9);
	// The table rows of a chunk come on top: as floats, the larger table's as read, and both tables' as read for
	// the next chunk, with their ids.
	const uint64_t s0 = scratch_bytes(data, 0, 1), s1 = scratch_bytes(data, 1, 2), s01 = scratch_bytes(data, 0, 2);
	data.rows_embd = 3;
	data.rows_raw_embd = 4;
	data.rows_ple = 7;
	data.rows_raw_ple = 2;
	data.rows_ids_embd = 5;
	data.rows_ids_ple = 6;
	CHECK(scratch_bytes(data, 0, 1) == s0 + 8 * (3 + 4 + 4 + 5) &&
		scratch_bytes(data, 1, 2) == s1 + 8 * (7 + 2 + 2 + 6));
	CHECK(scratch_bytes(data, 0, 2) == s01 + 8 * (3 + 7 + 4 + 4 + 5 + 2 + 6) && scratch_bytes(data, 2, 3) == s2);
	data.head_graph = 50;  // on every stage
	CHECK(scratch_bytes(data, 2, 3) == s2 + 50 && scratch_bytes(data, 0, 1) == s0 + 8 * (3 + 4 + 4 + 5) + 50);
}
