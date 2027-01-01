#include "simulator/run/run_facts.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

#include "device/kinds.h"
#include "planning/budget.h"
#include "planning/step_time.h"

using namespace protocol;

namespace simulator {

// A real node refuses the same layouts.
static Layout layout_of(const SimulateOptions &options)
{
	const int nodes = options.G * options.P * options.replication + options.extra_nodes;
	const Layout layout = make_block_layout(options.G, options.P, nodes, options.shards_per_node);
	if (const std::string why = planning::layout_refusal(layout); !why.empty())
		throw std::invalid_argument(why);
	return layout;
}

// --slow: how many times slower the device's CPU, memory and core are (device/kinds.h). Chosen by hand: no
// measured device stands behind it. A real run says its own (--kind ...:slow=X).
static constexpr double slow_node_times = 3;

static void add_slow_nodes(
	device::Devices &devices, const std::vector<int> &slow, int nodes, const device::DeviceSpec &nominal)
{
	if (slow.empty())
		return;
	for (int node : slow) {
		if (node < 0 || node >= nodes)
			throw std::invalid_argument(std::format("--slow {}: nodes 0 to {}", node, nodes - 1));
		if (devices.kind_or_nominal(node))
			throw std::invalid_argument(std::format("--slow {}: it is of a --kind already", node));
	}
	device::DeviceSpec spec = nominal;
	spec.memory_gbs /= slow_node_times;
	// ops is what the device takes beyond the host's CPU, for each ns that the host takes.
	spec.extra_ns_per_op_ns = (1 + spec.extra_ns_per_op_ns) * slow_node_times - 1;
	// The core: the kernel's work on a datagram and each instruction of the protocol. A message has as many
	// instructions.
	const auto slowed = [](uint64_t cost) {
		return static_cast<uint64_t>(std::llround(static_cast<double>(cost) * slow_node_times));
	};
	spec.core.datagram_in_ns = slowed(spec.core.datagram_in_ns);
	spec.core.datagram_out_ns = slowed(spec.core.datagram_out_ns);
	spec.core.instruction_ps = slowed(spec.core.instruction_ps);
	devices.add("slow", spec, slow);
}

// A message costs a core what the model counts for it (InputInstructions), so that the plan and the conditions reckon
// with what the nodes are charged.
static device::Devices devices_of(const SimulateOptions &options, int nodes)
{
	device::DeviceSpec nominal = options.device;
	nominal.core.message_instructions = options.config.model.input_instructions.message;
	device::Devices devices(nominal);
	for (const device::KindOption &kind : device::parse_kinds(options.kinds, nodes, device::SlowOption::refused)) {
		device::DeviceSpec spec = nominal;
		for (const auto &[option, value] : kind.options)
			option->set(spec, value);
		devices.add(kind.name, spec, kind.nodes);
	}
	add_slow_nodes(devices, options.slow_nodes, nodes, nominal);
	return devices;
}

static device::NetworkSpec network_of(const SimulateOptions &options, const device::Devices &devices)
{
	device::NetworkSpec network = static_cast<const device::NetworkSpec &>(options.network);
	network.core = devices.nominal().core;
	return network;
}

// The conditions that the plan of a real run would have, by the made-up model's times.
static planning::Conditions conditions_of(
	const ModelOnLayout &model, const device::NetworkSpec &network, const device::Devices &devices)
{
	planning::Demands demands;
	demands.shape = model.shape;
	// Only the reading of the weights, then only the ops.
	for (int stage = 0; stage < model.layout.G; stage++) {
		demands.reads_s.push_back(model.compute_s(stage, 1, { .read_ratio = 1, .op_ratio = 0 }));
		demands.ops_s.push_back(model.compute_s(stage, 1, { .read_ratio = 0, .op_ratio = 1 }));
	}
	return planning::conditions(demands, model.layout, network, model.settings, devices);
}

static Settings run_settings(const SimulateOptions &options, const Layout &layout, const device::NetworkSpec &network,
	const device::Devices &devices)
{
	const auto is_given = [&](const std::string &setting) { return options.given.contains("set " + setting); };
	Settings settings = options.settings;
	Settings derived = settings;
	set_from_network(derived, options.network);
	if (!is_given("one_way_delay_ms"))
		settings.one_way_delay_ms = derived.one_way_delay_ms;
	if (!is_given("max_jitter_ms"))
		settings.max_jitter_ms = derived.max_jitter_ms;
	if (!is_given("up_mbit"))
		settings.up_mbit = derived.up_mbit;
	if (!is_given("down_mbit"))
		settings.down_mbit = derived.down_mbit;
	const ModelOnLayout model(layout, settings, options.config.model);
	return planning::run_settings(settings, is_given("failure_timeout_ms"), conditions_of(model, network, devices));
}

RunFacts::RunFacts(const SimulateOptions &run_options)
	: options(run_options),
	  layout(layout_of(options)),
	  devices(devices_of(options, layout.N)),
	  network(network_of(options, devices)),
	  settings(run_settings(options, layout, network, devices)),
	  model(layout, settings, options.config.model),
	  conditions(conditions_of(model, network, devices))
{
}

double RunFacts::lost_share() const
{
	// Any value well above the loss of a run that can finish does. Chosen by hand.
	constexpr double max_lost_share = 0.9;
	return std::min(max_lost_share, options.network.loss + options.network.late_probability);
}

double RunFacts::lost_ask_share() const { return planning::unanswered_share(lost_share()); }

}  // namespace simulator
