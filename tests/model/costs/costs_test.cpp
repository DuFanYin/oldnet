// Tests of what a layout's layers cost a node (model/costs/), on the tiny model.
#include <cstddef>
#include <cstdint>
#include <vector>

#include "model/costs/graph_sizes.h"
#include "model/costs/layer_costs.h"
#include "model/gguf_model.h"
#include "planning/model_data.h"
#include "tests/check.h"
#include "tests/model/tiny_model.h"

using namespace model;

namespace {

constexpr int n_ctx = 256, chunk = 8;  // a KV cache's positions, a prompt's chunk

}  // namespace

// One of two nodes a layer holds less of each layer than the layer, and waits at all-reduces that one node alone has
// none of.
TEST(model_costs_are_of_a_nodes_share_of_each_layer)
{
	const TinyModel tiny;
	GgufModel gguf;
	gguf.open(tiny.path);
	const planning::ModelData whole = model_costs(gguf, 1, 1, n_ctx, chunk, {});
	const planning::ModelData half = model_costs(gguf, 2, 2, n_ctx, chunk, {});
	CHECK(whole.layer.size() == 3 && half.layer.size() == 3);
	for (size_t il = 0; il < 3; il++) {
		CHECK(whole.layer[il].weights > 0 && half.layer[il].weights < whole.layer[il].weights);
		CHECK(whole.layer[il].allreduces.empty() && !half.layer[il].allreduces.empty());
		CHECK(half.layer[il].kv_cache > 0 && half.layer[il].kv_cache <= whole.layer[il].kv_cache);
		CHECK(!whole.layer[il].attention);  // every layer of the tiny model is recurrent
	}
	const size_t streams = (size_t)TinyModel::E * TinyModel::hc * sizeof(float);
	CHECK(whole.stage_output_bytes_per_token == streams && whole.handoff_bytes_per_token == 0);
	CHECK(half.stage_output_bytes_per_token == streams + TinyModel::hc * sizeof(float) &&
		half.handoff_bytes_per_token > 0);
	CHECK(whole.graphs.size() == 1 && half.graphs.size() == 1 && whole.head_graph > 0);
}

// Every tensor of the tiny model divides evenly over two nodes, so their graphs are one table; it has a prompt's
// chunk and a decode step, each with every layer's graphs.
TEST(graph_tables_have_every_layers_graphs_of_a_chunk_and_of_a_decode_step)
{
	const TinyModel tiny;
	GgufModel gguf;
	gguf.open(tiny.path);
	for (int P : { 1, 2 }) {
		const std::vector<planning::GraphTable> tables = graph_tables(gguf, P, {}, n_ctx, chunk);
		CHECK(tables.size() == 1 && tables[0].carry > 0);
		for (int kind = 0; kind < 2; kind++) {
			CHECK(!tables[0].split[kind].empty() && !tables[0].split[kind][0].empty());
			for (const std::vector<planning::StepGraphs> &shape : tables[0].split[kind])
				for (const planning::StepGraphs &graphs : shape) {
					CHECK(graphs.layer.size() == 3);
					for (const planning::LayerGraphs &layer : graphs.layer)
						CHECK(layer.open_first.kept > 0 && layer.rest.kept > 0);
					CHECK(graphs.last[0].kept > 0 && graphs.last[1].kept >= graphs.last[0].kept);
				}
		}
		// a chunk's graphs take more than a decode step's
		CHECK(tables[0].split[0][0][0].layer[1].rest.kept > tables[0].split[1][0][0].layer[1].rest.kept);
		CHECK(tables == graph_tables(gguf, P, {}, n_ctx, chunk));
	}
}

TEST(head_graph_bytes_grow_with_a_nodes_rows_of_the_head)
{
	const TinyModel tiny;
	GgufModel gguf;
	gguf.open(tiny.path);
	const uint64_t half = head_graph_bytes(gguf, TinyModel::vocab / 2),
		       all = head_graph_bytes(gguf, TinyModel::vocab);
	CHECK(half > 0 && all > half);
}
