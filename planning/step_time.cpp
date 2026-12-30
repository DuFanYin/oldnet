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
