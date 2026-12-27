#include "simulator/model/model_on_layout.h"

#include <algorithm>
#include <format>
#include <stdexcept>

using namespace protocol;

namespace simulator {

ModelOnLayout::ModelOnLayout(const Layout &layout, const Settings &settings, const FakeModel &model)
	: layout(layout),
	  settings(settings),
	  fake_model(model)
{
	for (const size_t stages :
		{ fake_model.stage_allreduces.size(), fake_model.stage_ms.size(), fake_model.stage_tail_ms.size() })
		if (stages != 0 && (int)stages != layout.G)
			throw std::invalid_argument(std::format(
				"the model's profile is of {} stages, the layout has {}", stages, layout.G));
	shape = ModelShape(layout.G);
	for (int stage = 0; stage < layout.G; stage++)
		shape.stages[(size_t)stage] = stage_shape(stage);
	group_id = make_group_id(layout, make_group_config(settings, shape), make_timing(settings));
}

ModelShape::StageShape ModelOnLayout::stage_shape(int stage) const
{
	ModelShape::StageShape stage_shape;
	if (is_tensor_parallel() && !fake_model.stage_allreduces.empty()) {
		stage_shape.allreduces = fake_model.stage_allreduces[(size_t)stage];
	} else if (is_tensor_parallel()) {
		const int count = fake_model.allreduce_count - (hands_off(stage) ? 1 : 0);
		const size_t own = std::min(fake_model.own_bytes, fake_model.partial_bytes);
		stage_shape.allreduces.assign(
			(size_t)count, AllreduceBytes{ .own = own, .added = fake_model.partial_bytes - own });
	}
	if (hands_off(stage))
		stage_shape.handoff = AllreduceBytes{ .own = 0, .added = fake_model.partial_bytes };
	stage_shape.output_bytes_per_token = stage + 1 < layout.G ? output_bytes() : fake_model.head_input_bytes;
	stage_shape.weights_bytes = (uint64_t)(fake_model.shard_mb * 1e6);
	if (layout.reads_tables(stage)) {
		stage_shape.row_history_tokens = fake_model.rows_history;
		stage_shape.tables_bytes = (uint64_t)(fake_model.tables_mb * 1e6);
	}
	return stage_shape;
}

int ModelOnLayout::allreduce_count(int shard, bool is_final) const
{
	const bool has_head_allreduce = layout.is_last_stage(shard) && is_final && layout.S > 1;
	return stage_allreduce_count(layout.stage(shard)) + (has_head_allreduce ? 1 : 0);
}

// A step is a stretch of compute before each of its all-reduces, the handoff's included, and one more at the end. All
// stretches of a step are equally long. If the model gives no all-reduces by stage, a step has allreduce_count + 1
// stretches on every layout.
double ModelOnLayout::compute_stretch_ns(int stage, int token_count, const device::Slower &slower) const
{
	const int count = fake_model.stage_allreduces.empty()
		? fake_model.allreduce_count
		: stage_allreduce_count(stage) + (hands_off(stage) ? 1 : 0);
	return fake_model.step_duration_ms(stage, token_count, slower) * 1e6 / (count + 1);
}

double ModelOnLayout::after_handoff_ns(int stage, int token_count, const device::Slower &slower) const
{
	if (!hands_off(stage) || fake_model.stage_tail_ms.empty())
		return 0;
	const double slowdown = fake_model.step_duration_ms(stage, token_count, slower) /
		fake_model.step_duration_ms(stage, token_count);
	const double tail = fake_model.stage_tail_ms[(size_t)stage] * 1e6 * slowdown;
	return std::min(tail, 2 * compute_stretch_ns(stage, token_count, slower));
}

ModelOnLayout::DatagramContent ModelOnLayout::content_of(const std::vector<char> &datagram) const
{
	const std::optional<ValueKind> piece_kind = find_piece_kind(datagram, group_id);
	if (!piece_kind)
		return DatagramContent::message;
	const bool is_of_the_model = *piece_kind == ValueKind::weights || *piece_kind == ValueKind::tables;
	return is_of_the_model ? DatagramContent::bulk_piece : DatagramContent::piece;
}

}  // namespace simulator
