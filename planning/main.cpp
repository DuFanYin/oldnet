// plan: prints the plan of a layout. Nothing runs. It prints the settings and the datagram's sizes; a node's memory,
// stage by stage and item by item (planning/budget.h); the chosen numbers against their conditions
// (planning/numbers.h); and those conditions. The stages' table and the lines that begin with settings:, format:,
// figures: or conditions: are for programs. The rest is for people.
//
//   plan <model data> [--replication k] [--extra-nodes s] [--shards-per-node C] [--mem-mb M]
//        [--core in,out,ps,instructions] [--set NAME=VALUE]..
//
// - Layout: the data's S / P stages of P shards, k nodes a shard (default 1) and s nodes besides (default 0), each
//   storing C shards (default 8; make_block_layout).
// - Device: the compute node's (device/spec.h). Its memory is what a node may use of it, or M MiB; its socket limits
//   and its cap on kept graphs are its own. --core gives its core: ns to take in a datagram, ns to send one, ps an
//   instruction, instructions to take in a message (the device's own profile leaves the last one 0).
// - Network: the default one (device/network.h), with the device's core.
// - Settings: the defaults, then the times that follow from the network (set_from_network), then --set. The
//   failure timeout, unless set, is the one the conditions leave (planning::failure_timeout_ms).
//
// Exit status: 1 if the plan is refused (Budget::refusal), after all of it is printed; 2 on an error.
#include <algorithm>
#include <cstdio>
#include <format>
#include <optional>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "device/devices.h"
#include "device/network.h"
#include "planning/budget.h"
#include "planning/model_data.h"
#include "planning/numbers.h"
#include "protocol/base/allreduce_load.h"
#include "protocol/base/layout.h"
#include "protocol/base/number.h"
#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"

namespace {

[[noreturn]] void usage(const std::string &wrong)
{
	throw std::invalid_argument(std::format(
		"plan: {}\nusage: plan <model data> [--replication k] [--extra-nodes s] [--shards-per-node C] [--mem-mb M] "
		"[--core in,out,ps,instructions] [--set NAME=VALUE]..",
		wrong));
}

template <class Number> Number number_of(const std::string &option, const std::string &text)
{
	const std::optional<Number> number = protocol::parse_number<Number>(text);
	if (!number)
		usage(std::format("{} {}: not a number it takes", option, text));
	return *number;
}

// Two lines: the plan's settings, and the sizes that the datagram format gives (protocol/transport/datagram.h).
void print_settings(const protocol::Settings &settings)
{
	std::println(
		"settings: tick_ms {} refresh_interval_ms {} gossip_interval_ms {} failure_timeout_ms {} retry_interval_ms {} up_mbit {} down_mbit {} "
		"chunk_len {} n_ctx {} loss {} range_kb {}",
		settings.tick_ms, settings.refresh_interval_ms, settings.gossip_interval_ms,
		settings.failure_timeout_ms, settings.retry_interval_ms, settings.up_mbit, settings.down_mbit,
		settings.chunk_len, settings.n_ctx, settings.loss, settings.range_kb);
	std::println(
		"format: min_mtu {} ip_udp_header_bytes {} piece_bytes {} max_header_bytes {} ask_bytes {} min_header_bytes {} lane_record_bytes {} "
		"piece_header_bytes {}",
		device::min_mtu, device::ip_udp_header_bytes, protocol::piece_bytes, protocol::max_header_bytes,
		protocol::ask_bytes, protocol::min_header_bytes, protocol::lane_record_bytes,
		protocol::piece_header_bytes);
}

// One line; times in seconds.
void print_conditions(const planning::Conditions &conditions)
{
	std::println(
		"conditions: N {} G {} P {} one_way_delay_s {:.6f} tick_s {:.6f} up_mbit {:.3f} loss {:.6f} load_s {:.6f} pull_s {:.6f} "
		"step_s {:.6f}",
		conditions.N, conditions.G, conditions.P, conditions.one_way_delay_s, conditions.tick_s,
		conditions.up_mbit, conditions.loss, conditions.load_s, conditions.pull_s, conditions.step_s);
}

}  // namespace

int main(int argc, char **argv)
try {
	if (argc < 2)
		usage("a model's data, first");
	const planning::ModelData data = planning::read_model_data(argv[1]);
	if (data.P < 1 || data.S < data.P || data.S % data.P)
		usage(std::format("{}: {} shards of {} a stage", argv[1], data.S, data.P));
	int nodes_per_shard = 1, extra_nodes = 0, shards_per_node = 8;
	double mem_mib = -1;
	const device::DeviceFacts &compute_node = device::compute_node;
	device::DeviceSpec device = device::make_duo256m();
	protocol::Settings settings;
	std::vector<std::string> assignments;
	for (int index = 2; index < argc; index++) {
		const std::string option = argv[index];
		if (index + 1 >= argc)
			usage(std::format("{} wants a value", option));
		const std::string value = argv[++index];
		if (option == "--replication")
			nodes_per_shard = number_of<int>(option, value);
		else if (option == "--extra-nodes")
			extra_nodes = number_of<int>(option, value);
		else if (option == "--shards-per-node")
			shards_per_node = number_of<int>(option, value);
		else if (option == "--mem-mb")
			mem_mib = number_of<double>(option, value);
		else if (option == "--core") {
			unsigned long long receive_ns, send_ns, instruction_ps, message_instructions;
			int end = -1;
			if (std::sscanf(value.c_str(), "%llu,%llu,%llu,%llu%n", &receive_ns, &send_ns, &instruction_ps,
				    &message_instructions, &end) != 4 ||
				end != (int)value.size())
				usage(std::format("--core {}: not in,out,ps,instructions", value));
			device.core = { receive_ns, send_ns, instruction_ps, message_instructions };
		} else if (option == "--set")
			assignments.push_back(value);
		else
			usage(std::format("unknown option {}", option));
	}
	if (nodes_per_shard < 1 || extra_nodes < 0 || shards_per_node < 1)
		usage("--replication at least 1, --extra-nodes at least 0, --shards-per-node at least 1");
	device.memory_bytes = (uint64_t)((mem_mib >= 0 ? mem_mib : compute_node.memory_mib) * 1048576);
	device.socket_limits = compute_node.socket_limits;
	device::NetworkSpec network;
	network.core = device.core;
	set_from_network(settings, network);
	settings.n_ctx = data.n_ctx;
	settings.chunk_len = data.tokens;
	for (const std::string &assignment : assignments) {
		const size_t equals = assignment.find('=');
		if (equals == std::string::npos ||
			!protocol::set_setting(settings, assignment.substr(0, equals), assignment.substr(equals + 1)))
			usage(std::format("--set {}: no such setting, or not a value of it", assignment));
	}
	const int G = data.S / data.P;
	const protocol::Layout layout =
		protocol::make_block_layout(G, data.P, G * data.P * nodes_per_shard + extra_nodes, shards_per_node);
	const device::Devices devices(device);
	const uint64_t graph_cap =
		compute_node.graph_cap_mib < 0 ? UINT64_MAX : (uint64_t)(compute_node.graph_cap_mib * 1048576);
	const auto conditions = [&](const planning::Budget &budget) {
		return planning::conditions(planning::demands_of(data, layout, budget.first, device.memory_gbs), layout,
			network, settings, devices);
	};
	// The default timeout depends on the conditions, and those on the division: a first budget gives it.
	if (std::none_of(assignments.begin(), assignments.end(),
		    [](const std::string &assignment) { return assignment.starts_with("failure_timeout_ms="); })) {
		const planning::Budget first_budget =
			planning::layout_budget(data, layout, network, settings, graph_cap, devices);
		settings.failure_timeout_ms = planning::failure_timeout_ms(conditions(first_budget),
			settings.failure_timeout_ms, settings.refresh_interval_ms, settings.gossip_interval_ms);
	}
	const planning::Budget budget = planning::layout_budget(data, layout, network, settings, graph_cap, devices);
	std::println(
		"plan: {} stages of {} shards, {} nodes, each storing {} shards", G, data.P, layout.N, shards_per_node);
	print_settings(settings);
	budget.print(stdout);
	print_conditions(conditions(budget));
	if (const std::string why = budget.refusal(); !why.empty()) {
		std::println("plan: refused: {}", why);
		return 1;
	}
	return 0;
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 2;
}
