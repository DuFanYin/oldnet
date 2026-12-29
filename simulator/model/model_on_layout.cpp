#include "simulator/model/model_on_layout.h"

#include <algorithm>
#include <format>
#include <stdexcept>

#include "common/indexed_vector.h"

using namespace protocol;

namespace simulator {

ModelOnLayout::ModelOnLayout(const Layout &run_layout, const Settings &run_settings, const FakeModel &model)
	: layout(run_layout),
	  settings(run_settings),
	  fake_model(model)
{
	for (const int stages :
		{ fake_model.stage_allreduces.size(), fake_model.stage_read_ms.size(), fake_model.stage_ops_ms.size(),
			fake_model.stage_token_ms.size(), fake_model.stage_after_output_ms.size(),
			fake_model.stage_snapshot_bytes.size(), fake_model.stage_snapshot_position_bytes.size() })
		if (stages != 0 && stages != layout.G)
			throw std::invalid_argument(std::format(
				"the model's profile is of {} stages, the layout has {}", stages, layout.G));
	shape = ModelShape(layout.G);
	for (int stage = 0; stage < layout.G; stage++)
		shape.stages[stage] = stage_shape(stage);
	group_id = make_group_id(layout, make_group_config(settings, shape), make_timing(settings));
}

ModelShape::StageShape ModelOnLayout::stage_shape(int stage) const
{
	ModelShape::StageShape stage_shape;
	if (is_tensor_parallel() && !fake_model.stage_allreduces.empty()) {
		stage_shape.allreduces = fake_model.stage_allreduces[stage];
	} else if (is_tensor_parallel()) {
		const int count = fake_model.allreduce_count - (has_handoff(stage) ? 1 : 0);
		const size_t own = std::min(fake_model.own_bytes_per_token, fake_model.partial_sum_bytes_per_token);
		stage_shape.allreduces.assign(
			count, AllreduceBytes{ .own = own, .added = fake_model.partial_sum_bytes_per_token - own });
	}
	if (has_handoff(stage))
		stage_shape.handoff = AllreduceBytes{ .own = 0, .added = fake_model.partial_sum_bytes_per_token };
	stage_shape.output_bytes_per_token =
		stage + 1 < layout.G ? output_bytes_per_token() : fake_model.head_input_bytes_per_token;
	stage_shape.weights_bytes = static_cast<uint64_t>(fake_model.shard_mb * 1e6);
	const auto of_stage = [stage](const IndexedVector<double> &by_stage, double each) {
		return static_cast<uint64_t>(by_stage.empty() ? each : by_stage[stage]);
	};
	stage_shape.snapshot_bytes = of_stage(fake_model.stage_snapshot_bytes, fake_model.snapshot_bytes);
	stage_shape.snapshot_position_bytes =
		of_stage(fake_model.stage_snapshot_position_bytes, fake_model.snapshot_position_bytes);
	if (layout.reads_tables(stage)) {
		stage_shape.row_history_tokens = fake_model.row_history_tokens;
		stage_shape.tables_bytes = static_cast<uint64_t>(fake_model.tables_mb * 1e6);
	}
	return stage_shape;
}

int ModelOnLayout::allreduce_count(int shard, bool yields_token) const
{
	const bool has_head_allreduce = layout.is_last_stage(shard) && yields_token && layout.S > 1;
	return stage_allreduce_count(layout.stage(shard)) + (has_head_allreduce ? 1 : 0);
}

double ModelOnLayout::compute_stretch_ns(
	int stage, int token_count, const device::DeviceSlowdown &device_slowdown) const
{
	return fake_model.step_duration_ms(stage, token_count, device_slowdown) * 1e6 / compute_stretch_count(stage);
}

double ModelOnLayout::after_output_ns(int stage, int token_count, const device::DeviceSlowdown &device_slowdown) const
{
	if (!has_handoff(stage) || fake_model.stage_after_output_ms.empty())
		return 0;
	const double slowdown = fake_model.step_duration_ms(stage, token_count, device_slowdown) /
		fake_model.step_duration_ms(stage, token_count);
	const double measured_ns = fake_model.stage_after_output_ms[stage] * 1e6 * slowdown;
	return std::min(measured_ns, 2 * compute_stretch_ns(stage, token_count, device_slowdown));
}

ModelOnLayout::DatagramContent ModelOnLayout::content_of(const std::vector<char> &datagram) const
{
	const std::optional<ValueKind> piece_kind = find_piece_kind(datagram, group_id);
	if (!piece_kind)
		return DatagramContent::message;
	return is_range(*piece_kind) ? DatagramContent::bulk_piece : DatagramContent::piece;
}

}  // namespace simulator
