#include "planning/step_time.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <utility>

#include "common/expect.h"
#include "common/numbers.h"
#include "planning/stage.h"

using namespace protocol;

namespace planning {

Demands demands_of(
	const ModelData &data, const Layout &layout, const common::IndexedVector<int> &first, double memory_gbs)
{
	const Speeds speeds{ {}, memory_gbs };
	Demands demands;
	demands.shape = ModelShape(layout.G);
	for (int stage = 0; stage < layout.G; stage++) {
		const int first_layer = first[stage], end_layer = first[stage + 1];
		const StageCost cost = stage_cost(data, first_layer, end_layer);
		ModelShape::StageShape &stage_shape = demands.shape.stages[stage];
		for (int layer = first_layer; layer < end_layer; layer++)
			stage_shape.allreduces.append_range(data.layer[layer].allreduces);
		// The last all-reduce of such a stage is the handoff. The stage does not wait for its sum.
		if (layout.P > 1 && stage + 1 < layout.G) {
			stage_shape.allreduces.pop_back();
			stage_shape.handoff.added = data.handoff_bytes_per_token;
		}
		stage_shape.output_bytes_per_token =
			stage + 1 < layout.G ? data.stage_output_bytes_per_token : data.embd_bytes_per_token;
		set_stored_sizes(stage_shape, cost);
		// The model's, under any settings: conditions() asks whether snapshots are taken.
		set_snapshot_sizes(stage_shape, cost);
		demands.reads_s.push_back(read_ms(speeds,
						  cost.read - data.head_rows.read -
							  (end_layer == data.n_layer() ? data.head_mix.read : 0)) /
			1e3);
	}
	return demands;
}

StageStep stage_step(const ModelShape &shape, int stage, double compute_s, int token_count, int P,
	const device::NetworkSpec &network, const Settings &settings)
{
	GroupConfig group_config = make_group_config(settings, shape);
	group_config.link.up_mbit = network.up_mbit;
	group_config.link.one_way_delay =
		common::Duration::from_ns(static_cast<uint64_t>(std::llround(network.one_way_delay_ms() * 1e6)));
	StageStep step{ compute_s + (network.one_way_delay_ms() / 1e3 + settings.tick_ms / 1e3),
		protocol::step_uplink_bytes(P, group_config, stage, token_count) };
	const ModelShape::StageShape &stage_shape = shape.stages[stage];
	AllreduceWay way{ .may_be_sliced = group_config.allreduce_slices };
	for (const AllreduceBytes &allreduce : stage_shape.allreduces)
		step.duration_s += allreduce_ms(network, P, allreduce, token_count, way) / 1e3;
	way.is_handoff = true;
	if (stage_shape.handoff != AllreduceBytes{})
		step.duration_s += allreduce_ms(network, P, stage_shape.handoff, token_count, way) / 1e3;
	return step;
}

double replay_step_s(const ModelShape &shape, int stage, int P, double compute_s, const device::CoreCosts &core,
	const ProtocolWork &work, const Settings &settings)
{
	const ModelShape::StageShape &stage_shape = shape.stages[stage];
	const bool is_last = stage + 1 == shape.stages.size();
	const bool gives_handoff = stage_shape.handoff != AllreduceBytes{};
	const bool takes_handoff = stage > 0 && shape.stages[stage - 1].handoff != AllreduceBytes{};
	const int own_allreduces = stage_shape.allreduces.size();
	constexpr int head_stretches = 3;  // the head's rows, their all-reduce and the end of the step
	const int stretches = own_allreduces + 1 + (is_last ? head_stretches : gives_handoff ? 1 : 0);
	const int values_read = own_allreduces + (stage > 0 ? 1 : 0) + (takes_handoff ? 1 : 0);
	const double answer_s = common::ns_to_s(core.ns_of(work.answer_instructions));
	const double calls_s = stretches * (answer_s + work.answer_delay_s) + values_read * answer_s;

	const double tick_s = settings.tick_ms / 1e3;
	// An ask is repeated at the first tick after the retry interval.
	const double ask_interval_s = std::ceil(retry_interval_ms(settings) / settings.tick_ms - 1e-9) * tick_s;
	const double ask_s = common::ns_to_s(core.message_in_ns() + core.datagram_out_ns);
	const double busy_share =
		common::ns_to_s(core.ns_of(work.tick_instructions)) / tick_s + (P - 1) * ask_s / ask_interval_s;
	return (compute_s + calls_s) / (1 - busy_share);
}

StepPiecesCore step_pieces_core(
	const Graph &graph, int stage, int token_count, const device::CoreCosts &core, const ProtocolWork &work)
{
	const auto load_of = [&](const AllreduceBytes &per_token, SummedBy summed_by) {
		return step_allreduce_load(graph.layout().P, graph.config(), per_token, token_count, summed_by);
	};
	const auto handed_on = [&](int from_stage) {
		const ModelShape::StageShape &shape = graph.stage_shape(from_stage);
		return load_of(shape.handoff, SummedBy::next_stage).sent_datagrams +
			count_pieces(shape.output_bytes_per_token * static_cast<size_t>(token_count));
	};
	double received = 0, sent = 0;
	for (const AllreduceBytes &per_token : graph.stage_shape(stage).allreduces) {
		const AllreduceLoad load = load_of(per_token, SummedBy::own_stage);
		received += load.received_datagrams;
		sent += load.sent_datagrams;
	}
	if (stage > 0)
		received += handed_on(stage - 1);
	const double sent_on = stage < graph.last_stage() ? handed_on(stage) : 0;
	const double received_s = common::ns_to_s(core.datagram_in_ns + core.ns_of(work.piece_instructions));
	const double sent_s = common::ns_to_s(core.datagram_out_ns + core.ns_of(work.sent_piece_instructions));
	return { .taken_s = received * received_s, .given_in_stage_s = sent * sent_s, .given_on_s = sent_on * sent_s };
}

Conditions conditions(const Demands &demands, const Layout &layout, const device::NetworkSpec &network,
	const Settings &settings, const device::Devices &devices)
{
	Conditions result;
	result.N = layout.N;
	result.G = layout.G;
	result.P = layout.P;
	result.one_way_delay_s = network.one_way_delay_ms() / 1e3;
	result.tick_s = settings.tick_ms / 1e3;
	result.up_mbit = network.up_mbit;
	result.loss = settings.loss;
	const bool takes_snapshots = settings.snapshot_every > 0;
	if (takes_snapshots)
		result.copied_shards = std::max(layout.shards_per_node - 1, 0);
	const std::map<int, std::vector<int>> kinds = devices.nodes_by_kind(layout.N);
	for (int stage = 0; stage < layout.G; stage++) {
		const ModelShape::StageShape &stage_shape = demands.shape.stages[stage];
		const uint64_t range_bytes =
			std::min(stage_shape.weights_bytes, static_cast<uint64_t>(settings.range_kb) * 1024);
		double range_read_s = 0;  // on the slowest storage
		for (const auto &[kind, nodes] : kinds) {
			const device::DeviceSpec &device = devices.kinds[kind].spec;
			range_read_s =
				std::max(range_read_s, common::ns_to_s(device.storage.duration_ns(1, range_bytes)));
			device::NetworkSpec own_network = network;
			own_network.core = device.core;
			const device::DeviceSlowdown device_slowdown = devices.slowdown_of(kind);
			const double compute_s = device_slowdown.read_ratio * demands.reads_s[stage] +
				(demands.ops_s.empty() ? 0 : device_slowdown.op_ratio * demands.ops_s[stage]);
			const StageStep step =
				stage_step(demands.shape, stage, compute_s, 1, layout.P, own_network, settings);
			result.step_s = std::max(result.step_s, step.duration_s);
			if (takes_snapshots)
				result.step_uplink_s =
					std::max(result.step_uplink_s, step.uplink_bytes * 8 / (network.up_mbit * 1e6));
			result.chunk_step_s = std::max(result.chunk_step_s,
				stage_step(demands.shape, stage, settings.chunk_len * compute_s, settings.chunk_len,
					layout.P, own_network, settings)
					.duration_s);
			result.load_s = std::max(result.load_s,
				common::ns_to_s(device.storage.duration_ns(1, stage_shape.weights_bytes)));
		}
		const auto shard_bytes = static_cast<double>(stage_shape.weights_bytes);
		const double scan_late_s = common::ns_to_s(protocol::Timing{}.max_wakeup_delay.ns());
		result.pull_s = std::max(result.pull_s,
			weights_pull_s(shard_bytes, static_cast<double>(range_bytes), range_read_s, result, 0));
		result.longest_pull_s = std::max(result.longest_pull_s,
			weights_pull_s(
				shard_bytes, static_cast<double>(range_bytes), range_read_s, result, scan_late_s));
		if (takes_snapshots) {
			result.snapshot_s = std::max(result.snapshot_s,
				pull_s(static_cast<double>(stage_shape.snapshot_bytes_at(settings.n_ctx)),
					network.up_mbit));
			result.partial_sum_s = std::max(result.partial_sum_s,
				pull_s(static_cast<double>(stage_shape.handoff.own + stage_shape.handoff.added),
					network.up_mbit));
		}
	}
	return result;
}

double decode_step_ms(
	const ModelShape &shape, int P, const common::IndexedVector<uint64_t> &read_bytes, const Speeds &speeds)
{
	common::expect(read_bytes.size() == shape.stages.size());
	const device::NetworkSpec &network = speeds.network;
	const double one_way_ms = network.delay_ms;
	double ms = 3 * one_way_ms;
	for (int stage = 0; stage < read_bytes.size(); stage++) {
		const ModelShape::StageShape &stage_shape = shape.stages[stage];
		ms += read_ms(speeds, read_bytes[stage]);
		if (stage + 1 < read_bytes.size()) {
			const double output_ms =
				static_cast<double>(stage_shape.output_bytes_per_token) * 8 / (network.up_mbit * 1e3);
			const bool has_handoff = stage_shape.handoff != AllreduceBytes{};
			ms += output_ms +
				(has_handoff ? allreduce_ms(network, P, stage_shape.handoff, 1, { .is_handoff = true })
					     : one_way_ms);
		}
		for (const AllreduceBytes &allreduce : stage_shape.allreduces)
			ms += allreduce_ms(network, P, allreduce, 1);
	}
	return ms;
}

bool is_split_faster(const SplitEffect &effect, int P, const Speeds &speeds)
{
	const auto wait_ms = [&](const std::vector<AllreduceBytes> &allreduces) {
		double ms = 0;
		for (const AllreduceBytes &allreduce : allreduces)
			ms += allreduce_ms(speeds.network, P, allreduce, 1);
		return ms;
	};
	return read_ms(speeds, effect.saved_bytes) >
		wait_ms(effect.allreduces_split) - wait_ms(effect.allreduces_whole);
}

}  // namespace planning
