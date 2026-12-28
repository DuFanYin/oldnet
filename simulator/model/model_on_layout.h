// The made-up model on a run's layout: the model's shape as the nodes and requesters get it, the group's id, and how a
// step divides into all-reduces and stretches of compute. It keeps references to the layout, the settings and the
// model, which must outlive it.
#pragma once
#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"
#include "simulator/model/fake_model.h"

namespace simulator {

struct ModelOnLayout {
	// Throws std::invalid_argument if a profile has another number of stages than the layout.
	ModelOnLayout(const protocol::Layout &layout, const protocol::Settings &settings, const FakeModel &model);
	ModelOnLayout(const ModelOnLayout &) = delete;
	ModelOnLayout &operator=(const ModelOnLayout &) = delete;
	const protocol::Layout &layout;
	const protocol::Settings &settings;
	const FakeModel &fake_model;

	// With several shards a stage, its steps have all-reduces. A stage before the last hands off its last
	// all-reduce: the next stage adds the partial sums and waits for that sum before it computes.
	bool is_tensor_parallel() const
	{
		return layout.P > 1 && (!fake_model.stage_allreduces.empty() || fake_model.allreduce_count > 0);
	}
	bool has_handoff(int stage) const { return is_tensor_parallel() && stage < layout.G - 1; }
	bool waits_for_handoff(int stage) const { return stage > 0 && has_handoff(stage - 1); }
	// The model's shape as the nodes and requesters get it: for each stage the all-reduces of a step, the handoff,
	// the size of its output, weights and tables, and how many earlier tokens its table rows depend on.
	protocol::ModelShape shape;
	uint32_t group_id = 0;  // the group's id, with which its datagrams begin
	int stage_allreduce_count(int stage) const { return (int)shape.stages[(size_t)stage].allreduces.size(); }
	size_t output_bytes_per_token() const
	{
		return is_tensor_parallel() ? fake_model.output_bytes_per_token_with_handoff
					    : fake_model.output_bytes_per_token;
	}
	int allreduce_count(int shard, bool yields_token) const;  // its own and, if the step yields a token, the head's
	// A step computes before each all-reduce of its stage, the handoff included, and once more at the end.
	int compute_stretch_count(int stage) const
	{
		return stage_allreduce_count(stage) + (has_handoff(stage) ? 1 : 0) + 1;
	}
	// How long one stretch of compute of a step takes, on a device so much slower than the nominal one. All
	// stretches of a step are equally long.
	// after_output_ns: what is left of the last two stretches once the stage's output is produced. It is the same
	// share of a step on every device.
	double compute_stretch_ns(int stage, int token_count, const device::DeviceSlowdown &device_slowdown = {}) const;
	double after_output_ns(int stage, int token_count, const device::DeviceSlowdown &device_slowdown = {}) const;
	// What a datagram carries, which decides the work it costs a device: a message that says something; a piece of
	// a value that a step takes; or a piece of weights or tables (bulk_piece).
	enum class DatagramContent : uint8_t { message, piece, bulk_piece };
	DatagramContent content_of(const std::vector<char> &datagram) const;

private:
	protocol::ModelShape::StageShape stage_shape(int stage) const;
};

}  // namespace simulator
