#include "planning/stage.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <stdexcept>

#include "common/grid.h"
#include "common/indexed_vector.h"
#include "common/numbers.h"

namespace planning {

StageCost stage_cost(const ModelData &data, int first_layer, int end_layer, std::optional<uint64_t> graph_cap)
{
	StageCost cost;
	cost.layers = common::narrow<uint64_t>(end_layer - first_layer);
	auto add = [&](const ModelData::Item &item) {
		cost.weights += item.weights;
		cost.experts += item.experts;
		cost.read += item.read;
		cost.kv_cache += item.kv_cache;
		cost.kv_saved += item.kv_saved;
		cost.kv_saved_position += item.kv_saved_position;
		cost.load_read = std::max(cost.load_read, item.load_read);
		cost.load_gather = std::max(cost.load_gather, item.load_gather);
	};
	for (int layer = first_layer; layer < end_layer; layer++)
		add(data.layer[layer]);
	add(data.head_rows);
	if (end_layer == data.n_layer())
		add(data.head_mix);
	cost.tables = first_layer == 0 ? data.embd_table : 0;
	for (int64_t ple_layer : data.ple_layers)
		if (ple_layer >= first_layer && ple_layer < end_layer) {
			cost.tables += data.ple_table;
			cost.ple = true;
			break;
		}
	cost.scratch = scratch_bytes(data, first_layer, end_layer);
	cost.graphs_needed = graphs_kept(data, first_layer, end_layer);
	cost.graphs = graph_cap ? std::min(cost.graphs_needed, *graph_cap) : cost.graphs_needed;
	return cost;
}

namespace {

// The graphs of one step on a stage of layers [first_layer, end_layer).
GraphTotals stage_graphs(const ModelData &data, StepKind kind, const StepGraphs &step, int first_layer, int end_layer)
{
	GraphTotals totals;
	for (int layer = first_layer; layer < end_layer; layer++) {
		totals.add(layer == first_layer ? step.layer[layer].open_first : step.layer[layer].open_inner);
		totals.add(step.layer[layer].rest);
	}
	// The last graph without the head's input: on every stage but the last, and for a chunk. (A stage that ends in
	// a handoff has none. It has one more graph in its last layer instead, which takes less:
	// model/step/stage_plan.h.)
	if (end_layer < data.n_layer() || kind == prompt_chunk)
		totals.add(step.last[0]);
	if (end_layer == data.n_layer())
		totals.add(step.last[1]);
	return totals;
}

// The graphs of one kind of step that one KV cache keeps on a node of layers [first_layer, end_layer). kept: the most
// that one shape takes, with all its numbers of QSA blocks. The other two: the largest single graph of all shapes. On a
// stage with no attention layer every shape and number gives the same graphs, so the first is taken.
GraphTotals kind_graphs(const ModelData &data, const GraphTable &table, StepKind kind, int first_layer, int end_layer)
{
	bool attends = false;
	for (int layer = first_layer; layer < end_layer; layer++)
		attends = attends || data.layer[layer].attention;
	GraphTotals largest;
	for (size_t shape_index = 0; shape_index < (attends ? table.by_step_kind[kind].size() : 1); shape_index++) {
		GraphTotals shape;
		for (size_t count_index = 0; count_index < (attends ? table.by_step_kind[kind][shape_index].size() : 1);
			count_index++)
			shape.add(stage_graphs(data, kind, table.by_step_kind[kind][shape_index][count_index],
				first_layer, end_layer));
		largest.kept = std::max(largest.kept, shape.kept);
		largest.max_kept = std::max(largest.max_kept, shape.max_kept);
		largest.max_scratch = std::max(largest.max_scratch, shape.max_scratch);
	}
	return largest;
}

}  // namespace

uint64_t graphs_kept(const ModelData &data, int first_layer, int end_layer)
{
	uint64_t max_kept = 0;
	for (const GraphTable &table : data.graphs)
		for (const StepKind kind : { prompt_chunk, decode_step })
			max_kept = std::max(max_kept, kind_graphs(data, table, kind, first_layer, end_layer).kept);
	return max_kept;
}

uint64_t scratch_bytes(const ModelData &data, int first_layer, int end_layer)
{
	// For the group of ranks that takes most: the scratch's buffer, one refused graph and the carry buffer.
	uint64_t graphs = 0;
	for (const GraphTable &table : data.graphs) {
		uint64_t max_built = 0, max_refused = 0;
		for (const StepKind kind : { prompt_chunk, decode_step }) {
			const GraphTotals totals = kind_graphs(data, table, kind, first_layer, end_layer);
			max_built = std::max(max_built, totals.max_scratch);
			max_refused = std::max(max_refused, totals.max_kept);
		}
		graphs = std::max(graphs, max_built + max_refused + table.carry);
	}
	bool has_ple = false;
	for (int64_t ple_layer : data.ple_layers)
		has_ple = has_ple || (ple_layer >= first_layer && ple_layer < end_layer);
	// The table rows of a chunk: as floats, and as read (one table at a time). The next chunk's are read ahead and
	// kept from one step to the next: both tables as read, with their ids.
	const uint64_t rows = (first_layer == 0 ? data.rows_embd : 0) + (has_ple ? data.rows_ple : 0),
		       raw_rows = std::max(first_layer == 0 ? data.rows_raw_embd : 0, has_ple ? data.rows_raw_ple : 0),
		       rows_ahead = (first_layer == 0 ? data.rows_raw_embd + data.rows_ids_embd : 0) +
		(has_ple ? data.rows_raw_ple + data.rows_ids_ple : 0);
	return data.graph_meta + graphs + static_cast<uint64_t>(data.tokens) * (rows + raw_rows + rows_ahead) +
		data.head_graph;
}

namespace {

// What a saved state has besides the tensors: its head, and the token of each position. The planning knows no model, so
// they are said here again; tests/model/costs/costs_test.cpp holds them to what a KV cache saves.
constexpr uint64_t saved_head_bytes = 8 * sizeof(int32_t), saved_token_bytes = sizeof(int32_t);

}  // namespace

SnapshotBytes snapshot_bytes(const StageCost &cost)
{
	return { .fixed = sizeof(SavedStateLength) + saved_head_bytes + cost.kv_saved,
		.per_position = saved_token_bytes + cost.kv_saved_position };
}

void set_stored_sizes(protocol::ModelShape::StageShape &shape, const StageCost &cost)
{
	shape.weights_bytes = cost.weights;
	shape.tables_bytes = cost.tables;
}

void set_snapshot_sizes(protocol::ModelShape::StageShape &shape, const StageCost &cost)
{
	const SnapshotBytes snapshot = snapshot_bytes(cost);
	shape.snapshot_bytes = snapshot.fixed;
	shape.snapshot_position_bytes = snapshot.per_position;
}

uint64_t snapshot_install_bytes(const StageCost &cost, int positions)
{
	return positions > 0 ? snapshot_bytes(cost).at(positions) : 0;
}

uint64_t node_peak(const StageCost &cost, const MemoryOverhead &overhead)
{
	uint64_t running = cost.weights + cost.kv_cache + cost.layers * overhead.per_layer +
		(cost.ple ? overhead.ple : 0) + cost.scratch + cost.graphs + overhead.running +
		snapshot_install_bytes(cost, overhead.snapshot_positions);
	uint64_t loading = cost.weights + cost.load_bytes() + overhead.loading;
	running += page_tables(running);
	loading += page_tables(loading);
	return std::max(running, loading);
}

double allreduces_ms(const ModelData &data, int layer, const Speeds &speeds)
{
	double ms = 0;
	for (const protocol::AllreduceBytes &allreduce : data.layer[layer].allreduces)
		ms += allreduce_ms(speeds.network, data.P, allreduce, data.tokens);
	return ms;
}

common::IndexedVector<int> divide_layers(const ModelData &data, int G, const MemoryOverhead &overhead,
	const Speeds &speeds, std::optional<uint64_t> graph_cap, uint64_t memory)
{
	const int layer_count = data.n_layer();
	if (G < 1 || G > layer_count)
		throw std::runtime_error(std::format("{} stages for {} layers", G, layer_count));
	common::IndexedVector<double> waits_ms;  // by layer: ms a chunk waits at its all-reduces
	for (int layer = 0; layer < layer_count; layer++)
		waits_ms.push_back(allreduces_ms(data, layer, speeds));
	// The measures of a stage: its node's peak bytes; its pace at a chunk in ns (reading memory, and waiting at the
	// all-reduces); the bytes a token of a chunk reads. A chunk skips the output head, so the head's reads are left
	// out.
	enum Measure { peak, pace, read, measure_count };
	std::array<common::Grid<uint64_t>, measure_count> measured;  // of a stage: [first layer, end layer]
	measured.fill(common::Grid<uint64_t>(layer_count + 1, layer_count + 1));
	for (int first_layer = 0; first_layer < layer_count; first_layer++)
		for (int end_layer = first_layer + 1; end_layer <= layer_count; end_layer++) {
			const StageCost cost = stage_cost(data, first_layer, end_layer, graph_cap);
			measured[peak][first_layer, end_layer] = node_peak(cost, overhead);
			const uint64_t read_bytes =
				cost.read - data.head_rows.read - (end_layer == layer_count ? data.head_mix.read : 0);
			measured[read][first_layer, end_layer] = read_bytes;
			double ms = read_ms(speeds, read_bytes);
			for (int layer = first_layer; layer < end_layer; layer++)
				ms += waits_ms[layer];
			measured[pace][first_layer, end_layer] = static_cast<uint64_t>(std::llround(ms * 1e6));
		}
	using Cost = unsigned __int128;
	constexpr Cost no_cost = ~Cost{ 0 };
	std::array<uint64_t, measure_count> limit;
	limit.fill(UINT64_MAX);
	// What a division's cost is made of its stages': the largest, or the sum of their squares (the more even, the
	// less).
	enum class Total : uint8_t { largest, squares };
	// best[stage, end_layer]: over the divisions of layers [0, end_layer) into so many stages, each within the
	// limits, the least total of the measure.
	// from[stage, end_layer]: where the last stage of that division begins, the earliest if several are equal.
	common::Grid<Cost> best;
	common::Grid<int> from;
	const auto search = [&](Measure measure, Total total) {
		best.assign(G + 1, layer_count + 1, no_cost);
		from.assign(G + 1, layer_count + 1, -1);
		best[0, 0] = 0;
		for (int stage = 1; stage <= G; stage++)
			for (int end_layer = stage; end_layer <= layer_count - (G - stage); end_layer++)
				for (int first_layer = stage - 1; first_layer < end_layer; first_layer++) {
					const Cost before = best[stage - 1, first_layer];
					bool is_within = before != no_cost;
					for (size_t limited = 0; limited < measure_count; limited++)
						is_within = is_within &&
							measured[limited][first_layer, end_layer] <= limit[limited];
					if (!is_within)
						continue;
					const Cost of_stage = measured[measure][first_layer, end_layer];
					const Cost value = total == Total::squares ? before + of_stage * of_stage
										   : std::max(before, of_stage);
					if (value < best[stage, end_layer]) {
						best[stage, end_layer] = value;
						from[stage, end_layer] = first_layer;
					}
				}
		if (best[G, layer_count] == no_cost)
			throw std::runtime_error(std::format("dividing {} layers in {} stages", layer_count, G));
		return static_cast<uint64_t>(std::min<Cost>(best[G, layer_count], UINT64_MAX));
	};
	// Each search settles one preference of divide_layers (stage.h) and becomes a limit for the next, so their
	// order matters.
	const uint64_t lightest = search(peak, Total::largest);
	limit[peak] = memory && lightest <= memory ? memory : lightest;
	limit[pace] = search(pace, Total::largest);
	limit[read] = search(read, Total::largest);
	limit[peak] = search(peak, Total::largest);
	search(read, Total::squares);
	common::IndexedVector<int> division(G + 1, layer_count);
	for (int stage = G; stage > 0; stage--)
		division[stage - 1] = from[stage, division[stage]];
	return division;
}

}  // namespace planning
