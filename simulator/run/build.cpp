#include "simulator/run/build.h"

#include <algorithm>
#include <expected>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/numbers.h"
#include "common/time.h"
#include "simulator/cluster/faults.h"

using namespace protocol;

namespace simulator {

// As a real node's plan is made (planning/budget.h). The memory (--mem-mb) and the socket limits that are not given,
// and the limit on the graphs, are the compute node's (device/spec.h).
planning::Budget plan_of(const RunFacts &facts)
{
	const device::DeviceFacts &node = device::compute_node;
	device::Devices devices = facts.devices;
	for (device::DeviceKind &kind : devices.kinds) {
		if (!kind.spec.memory_bytes)
			kind.spec.memory_bytes = common::mib_to_bytes(node.memory_mib);
		if (!kind.spec.socket_limits.is_given())
			kind.spec.socket_limits = node.socket_limits;
	}
	return planning::layout_budget(*facts.options.model_data,
		{ .layout = facts.layout,
			.network = facts.network,
			.devices = devices,
			.settings = facts.settings,
			.is_timeout_set = true,
			.graph_cap = node.graph_cap_bytes() });
}

std::unique_ptr<SimulatedCluster> build(const RunFacts &facts, uint64_t seed)
{
	const SimulateOptions &options = facts.options;
	// A real node refuses the same plans.
	if (options.model_data)
		if (const std::string why = plan_of(facts).refusal(); !why.empty())
			throw std::invalid_argument(std::format("--model-data: {}", why));
	auto cluster = std::make_unique<SimulatedCluster>(
		facts.layout, facts.settings, facts.devices, options.network, options.config, seed);
	const bool is_regular = options.gap_after_start_s >= 0;
	for (int request = 0; request < options.requests; request++) {
		std::vector<int32_t> prompt;
		for (int i = 0; i < options.prompt; i++)
			prompt.push_back(below(
				mix64(1000 + common::narrow<uint64_t>(request), i), options.config.model.vocab_size));
		SimulatedCluster::RequestPlan plan{
			.prompt = std::move(prompt), .n_gen = options.n_gen, .start_s = options.first_start_s
		};
		if (is_regular)
			plan.start_s += request * options.gap_after_start_s;
		else if (options.gap_after_done_s >= 0)
			plan.gap_s = options.gap_after_done_s;
		if (options.one_requester && request > 0)
			plan.requester = 0;
		cluster->add_request(std::move(plan));
	}
	for (const std::string &fault : options.faults)
		if (const std::expected<void, std::string> scheduled = schedule_fault(cluster.get(), fault); !scheduled)
			throw std::invalid_argument(
				std::format("--fault {}: {} (simulator/cluster/faults.h)", fault, scheduled.error()));
	return cluster;
}

// A step of one token through every stage and the head, on the slowest kind of device, with one exchange for each
// all-reduce and one for the stage output.
static double slowest_step_s(const RunFacts &facts, const SimulationEnvironment &env)
{
	const SimulateOptions &options = facts.options;
	const FakeModel &model = options.config.model;
	const double exchange_s = (options.network.delay_ms + 2 * options.network.jitter_ms +
					  retry_interval_ms(env.settings) + 2 * env.settings.tick_ms) /
		1e3;
	double step_s =
		model.head_ms / 1e3 * facts.max_over_device_kinds([](const device::DeviceSlowdown &device_slowdown) {
		return device_slowdown.read_ratio;
	}) + exchange_s;
	constexpr bool yields_token = false;  // the head's time is counted above
	for (int stage = 0; stage < env.layout.G; stage++) {
		const int exchange_count = env.model.allreduce_count(env.layout.shard(stage, 0), yields_token) + 1;
		step_s += facts.max_over_device_kinds([&](const device::DeviceSlowdown &device_slowdown) {
			return model.step_duration_ms(stage, 1, device_slowdown);
		}) / 1e3 +
			exchange_count * exchange_s;
	}
	return step_s;
}

// For each request: the gap before it, and steps_margin times its steps. For each fault: failure timeouts, a shard
// pulled at a fraction of the slower link and read, and the steps of the longest request again. All of this counts from
// the last fault, which moves later when a fault aimed at a moment falls due.
Time latest_end_at(const RunFacts &facts, const SimulatedCluster &cluster)
{
	// It only ends a run that would not end by itself, so what is too much costs only the time until such a run is
	// given up, and what is too little fails a good one. Each is chosen by hand, and generous.
	constexpr int steps_margin = 6;        // a step waits for lost pieces, for others and for storages
	constexpr int pull_margin = 5;         // the provider's uplink carries other pulls and the steps too
	constexpr int timeouts_per_fault = 2;  // one until the loss is found, and one to spare
	const SimulateOptions &options = facts.options;
	const SimulationEnvironment &env = cluster.env;
	const double step_s = slowest_step_s(facts, env);
	const double link_mbit = std::max(1.0, std::min(options.network.up_mbit, options.network.down_mbit));
	const double load_s = facts.conditions.load_s + options.config.model.shard_mb * 8 / link_mbit * pull_margin;
	double longest_s = options.first_start_s + load_s;
	int32_t max_steps = 0;
	for (const auto &[request, reference] : env.references) {
		const int32_t steps = reference.last_step() + 1;
		longest_s +=
			std::max(options.gap_after_done_s, options.gap_after_start_s) + steps_margin * steps * step_s;
		max_steps = std::max(max_steps, steps);
	}
	longest_s += static_cast<double>(options.faults.size()) *
		(timeouts_per_fault * env.settings.failure_timeout_ms / 1e3 + load_s + max_steps * step_s);
	return cluster.last_fault_at + Duration::from_s(longest_s);
}

}  // namespace simulator
