// Shared by the planning's tests: the made-up data of a model, and the speeds its times are reckoned from.
#pragma once
#include "common/numbers.h"
#include "planning/model_data.h"
#include "planning/speeds.h"

// Made-up data of so many layers and two nodes a stage. The numbers are small, and some are equal so that divisions
// tie. Layer 1 is the PLE layer: it has three all-reduces, the others two. The head's mix is heavy to hold and light to
// read. A step has one shape and one number of QSA blocks. A chunk's graphs grow with the layer.
inline planning::ModelData make_made_up_data(int layer_count, unsigned seed)
{
	planning::ModelData data;
	data.P = 2;
	data.layer.resize(layer_count);
	for (int layer = 0; layer < layer_count; layer++) {
		seed = seed * 1103515245u + 12345u;
		planning::ModelData::Item &item = data.layer[layer];
		item.weights = 10 + (seed >> 16) % 4 * 5;
		item.read = item.weights / 2 + (seed >> 20) % 3;
		item.kv_cache = (seed >> 24) % 2;
		item.kv_saved = item.kv_cache;
		item.load_read = (seed >> 26) % 3;
		item.allreduces.assign(layer == 1 ? 3 : 2, protocol::AllreduceBytes{ 0, 4 });
	}
	data.tokens = 2;
	data.graph_meta = 11;
	data.head_rows.weights = 4;
	data.head_rows.read = 4;
	data.head_mix.weights = 22;
	data.head_mix.read = 6;
	data.ple_layers = { 1 };
	data.embd_table = 100;
	data.ple_table = 1000;
	// Each add_graph() is one graph: its bytes kept, and in the scratch.
	planning::GraphTable table;
	table.carry = 1;
	for (const planning::StepKind kind : { planning::prompt_chunk, planning::decode_step }) {
		const bool is_decode = kind == planning::decode_step;
		planning::StepGraphs step;
		step.layer.resize(layer_count);
		for (int layer = 0; layer < layer_count; layer++) {
			step.layer[layer].open_first.add_graph(is_decode ? 2 : 5, is_decode ? 1 : 3);
			step.layer[layer].open_inner.add_graph(is_decode ? 1 : 4, is_decode ? 1 : 2);
			const uint64_t number = common::narrow<uint64_t>(layer);
			step.layer[layer].rest.add_graph(is_decode ? 3 : 6 + number, is_decode ? 2 : 4 + number);
		}
		step.last[0].add_graph(is_decode ? 1 : 2, 1);
		step.last[1].add_graph(is_decode ? 2 : 3, 1);
		table.by_step_kind[kind] = { { step } };
	}
	data.graphs = { table };
	return data;
}

// One way takes 3 ms and memory reads a byte a ms, so that in the made-up data the reads weigh about as much in a
// stage's pace as the all-reduces.
inline planning::Speeds slow_speeds()
{
	planning::Speeds speeds;
	speeds.network.delay_ms = 3;
	speeds.memory_gbs = 1e-6;
	return speeds;
}
