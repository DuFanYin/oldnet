// The made-up model on a run's layout: the model's shape, the group's id, and how a step divides into all-reduces and
// stretches of compute. It keeps references to the layout, the settings and the model, which must outlive it.
#pragma once
#include <cstdint>
#include <optional>
#include <vector>

#include "common/numbers.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"
#include "simulator/model/fake_model.h"

namespace simulator {

struct ModelOnLayout {
	// Throws std::invalid_argument if a profile has another number of stages than the layout.
	ModelOnLayout(
		const protocol::Layout &run_layout, const protocol::Settings &run_settings, const FakeModel &model);
	ModelOnLayout(const ModelOnLayout &) = delete;
	ModelOnLayout &operator=(const ModelOnLayout &) = delete;
	const protocol::Layout &layout;
	const protocol::Settings &settings;
	const FakeModel &fake_model;

	bool is_tensor_parallel() const
	{
		return layout.P > 1 && (!fake_model.stage_allreduces.empty() || fake_model.allreduce_count > 0);
	}
	// With tensor parallelism a stage before the last hands off its last all-reduce: the next stage adds the
	// partial sums, and waits for that sum before it computes.
	bool has_handoff(int stage) const { return is_tensor_parallel() && stage < layout.G - 1; }
	bool waits_for_handoff(int stage) const { return stage > 0 && has_handoff(stage - 1); }
	protocol::ModelShape shape;  // as the nodes and requesters get it
	uint32_t group_id = 0;
	int stage_allreduce_count(int stage) const { return shape.stages[stage].allreduces.size(); }
	size_t output_bytes_per_token() const
	{
		return is_tensor_parallel() ? fake_model.output_bytes_per_token_with_handoff
					    : fake_model.output_bytes_per_token;
	}
	size_t output_bytes(int token_count) const
	{
		return output_bytes_per_token() * common::narrow<size_t>(token_count);
	}
	int allreduce_count(int shard, bool yields_token) const;  // its own and, if the step yields a token, the head's
	// A step computes before each all-reduce of its stage, the handoff included, and once more at the end.
	int compute_stretch_count(int stage) const
	{
		return stage_allreduce_count(stage) + (has_handoff(stage) ? 1 : 0) + 1;
	}
	// How long one stretch takes. All stretches of a step are equally long, but the stage's output is produced
	// after_output_ns before the end of the last two (0: only at the end).
	double compute_stretch_ns(int stage, int token_count, const device::DeviceSlowdown &device_slowdown = {}) const;
	double after_output_ns(int stage, int token_count, const device::DeviceSlowdown &device_slowdown = {}) const;
	// Of a whole step, without its waits.
	double compute_s(int stage, int token_count, const device::DeviceSlowdown &device_slowdown = {}) const
	{
		return compute_stretch_ns(stage, token_count, device_slowdown) * compute_stretch_count(stage) / 1e9;
	}
	// What a datagram carries, which decides what it costs a core (InputInstructions).
	enum class DatagramContent : uint8_t { message, piece, bulk_piece };
	DatagramContent content_of(const std::vector<char> &datagram) const;

private:
	protocol::ModelShape::StageShape stage_shape(int stage) const;
};

}  // namespace simulator
