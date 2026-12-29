// Tests of what a layout's layers cost a node (model/costs/), on the tiny model.
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <vector>

#include "model/costs/graph_sizes.h"
#include "model/costs/layer_costs.h"
#include "model/gguf_model.h"
#include "model/shard.h"
#include "planning/model_data.h"
#include "planning/stage.h"
#include "tests/check.h"
#include "tests/model/logged_steps.h"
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
	for (int il = 0; il < 3; il++) {
		CHECK(whole.layer[il].weights > 0 && half.layer[il].weights < whole.layer[il].weights);
		CHECK(whole.layer[il].allreduces.empty() && !half.layer[il].allreduces.empty());
		CHECK(half.layer[il].kv_cache > 0 && half.layer[il].kv_cache <= whole.layer[il].kv_cache);
		CHECK(!whole.layer[il].attention);  // every layer of the tiny model is recurrent
	}
	constexpr size_t streams = sizeof(float) * TinyModel::E * TinyModel::hc;
	CHECK(whole.stage_output_bytes_per_token == streams && whole.handoff_bytes_per_token == 0);
	CHECK(half.stage_output_bytes_per_token == streams + TinyModel::hc * sizeof(float) &&
		half.handoff_bytes_per_token > 0);
	CHECK(whole.graphs.size() == 1 && half.graphs.size() == 1 && whole.head_graph > 0);
}

// A snapshot as the planning reckons it (planning/stage.h) is the saved state and the 8 bytes that a storage puts
// before it, to the byte: but for the attention layer's pooled keys, which get a row of 64 bytes for every 4 positions
// and are reckoned 16 a position.
TEST(model_costs_of_a_snapshot_are_what_a_kv_cache_saves_at_every_position)
{
	const TinyModelOfAllKinds tiny;
	GgufModel gguf;
	gguf.open(tiny.path);
	constexpr int P = 2, positions = 64;
	const Stages stages{ { 0, 2, 4, 6 }, { .ple = true } };
	const planning::ModelData data = model_costs(gguf, P, stages.G() * P, positions, chunk, stages.splits);
	for (int stage = 0; stage < stages.G(); stage++) {
		const ShardNode node(tiny.path, shard_spec(stages, P, stage, 1, TinyModel::vocab), positions);
		const planning::SnapshotBytes planned = planning::snapshot_bytes(
			planning::stage_cost(data, stages.begin(stage), stages.end(stage), std::nullopt));
		for (int n = 0; n <= positions; n++)
			CHECK_EQ(planned.at(n) - (sizeof(planning::SavedStateLength) + node.kv_cache.saved_bytes(n)),
				stage == 1 ? 16u * static_cast<unsigned>(n % 4) : 0u,
				std::format("stage {} at {}", stage, n));
	}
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
			CHECK(!tables[0].by_step_kind[kind].empty() && !tables[0].by_step_kind[kind][0].empty());
			for (const std::vector<planning::StepGraphs> &shape : tables[0].by_step_kind[kind])
				for (const planning::StepGraphs &graphs : shape) {
					CHECK(graphs.layer.size() == 3);
					for (const planning::LayerGraphs &layer : graphs.layer)
						CHECK(layer.open_first.kept > 0 && layer.rest.kept > 0);
					CHECK(graphs.last[0].kept > 0 && graphs.last[1].kept >= graphs.last[0].kept);
				}
		}
		// a chunk's graphs take more than a decode step's
		CHECK(tables[0].by_step_kind[0][0][0].layer[1].rest.kept >
			tables[0].by_step_kind[1][0][0].layer[1].rest.kept);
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
