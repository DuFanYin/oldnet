// plan: a layout's plan by the planning, printed; nothing runs. The settings it is of and the datagram's sizes; what a
// compute node's plan of that layout decides (a node's memory stage by stage and item by item, the numbers chosen
// against their conditions: planning/budget.h, planning/numbers.h); and the conditions those numbers follow from. A
// program reads the lines that are a word and names and values after it (settings:, format:, figures:, conditions:) and the
// stages' table; the rest is for a person.
//
//   plan <model data> [--replication k] [--spares s] [--store C] [--mem-mb M] [--core in,out,ps,instructions]
//        [--set NAME=VALUE]..
//
// The layout: the data's S / P stages of P shards, k nodes a shard (1 unless given) and s nodes besides (1 unless
// given), each storing C shards (8 unless given; block_layout). The device: the compute node's (device/spec.h): what it
// may use of its memory, or M MiB; its sockets' limits; its graphs' cap; its core, or as --core gives it (ns a datagram
// taken in, ns one sent, ps an instruction, instructions a message taken in: the device's says none, which the layout's
// profile has). The network: its spec (device/network.h), its core the device's. The settings: their defaults, the
// times that follow from the network (derive_times), then those --set gives; the failure timeout, unless set, as the
// conditions leave it (planning::failure_timeout_ms). Exit 1 if the plan is refused (Budget::refusal: it says why), after all of it is printed.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "device/network.h"
#include "device/devices.h"
#include "planning/budget.h"
#include "planning/model_data.h"
#include "planning/numbers.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"

namespace {

[[noreturn]] void usage(const std::string &wrong)
{
	throw std::invalid_argument(std::format("plan: {}\nusage: plan <model data> [--replication k] [--spares s] [--store C] [--mem-mb M] "
						"[--core in,out,ps,instructions] [--set NAME=VALUE]..",
						wrong));
}

// the settings a plan is of, and the datagram's sizes the protocol's format
// gives (protocol/transport/datagram.h), a line each
void print_settings(const protocol::Settings &s)
{
	std::println("settings: tick_ms {} poll_ms {} meet_ms {} failure_timeout_ms {} ask_again_ms {} up_mbit {} down_mbit {} "
		     "chunk_len {} n_ctx {} loss {} range_kb {}",
		     s.tick_ms, s.poll_ms, s.meet_ms, s.failure_timeout_ms, s.ask_again_ms, s.up_mbit, s.down_mbit,
		     s.chunk_len, s.n_ctx, s.loss, s.range_kb);
	std::println("format: min_mtu {} ip_udp_header_bytes {} piece_bytes {} header_most {} ask_bytes {} head_bytes {} section_bytes {} "
		     "piece_head_bytes {}",
		     device::min_mtu, device::ip_udp_header_bytes, device::piece_bytes, protocol::header_most, protocol::ask_bytes,
		     protocol::head_bytes, protocol::section_bytes, protocol::piece_head_bytes);
}

// the conditions a plan's numbers follow from, a line (planning/numbers.h, Conditions; times in seconds)
void print_conditions(const planning::Conditions &c)
{
	std::println("conditions: N {} G {} P {} trip_s {:.6f} tick_s {:.6f} up_mbit {:.3f} loss {:.6f} load_s {:.6f} pull_s {:.6f} "
		     "step_s {:.6f}",
		     c.N, c.G, c.P, c.trip_s, c.tick_s, c.up_mbit, c.loss, c.load_s, c.pull_s, c.step_s);
}

}	// namespace

int main(int argc, char **argv)
try {
	if (argc < 2)
		usage("a model's data, first");
	const planning::ModelData data = planning::read_model_data(argv[1]);
	if (data.P < 1 || data.S < data.P || data.S % data.P)
		usage(std::format("{}: {} shards of {} a stage", argv[1], data.S, data.P));
	int k = 1, spares = 0, store = 8;
	double mem_mib = -1;
	const device::DeviceFacts &node = device::compute_node;
	device::DeviceSpec dev = device::duo256m();
	protocol::Settings set;
	std::vector<std::string> sets;
	for (int i = 2; i < argc; i++) {
		const std::string a = argv[i];
		if (i + 1 >= argc)
			usage(std::format("{} wants a value", a));
		const std::string v = argv[++i];
		if (a == "--replication")
			k = std::atoi(v.c_str());
		else if (a == "--spares")
			spares = std::atoi(v.c_str());
		else if (a == "--store")
			store = std::atoi(v.c_str());
		else if (a == "--mem-mb")
			mem_mib = std::atof(v.c_str());
		else if (a == "--core") {
			unsigned long long in, out, ps, message;
			int end = -1;
			if (std::sscanf(v.c_str(), "%llu,%llu,%llu,%llu%n", &in, &out, &ps, &message, &end) != 4 || end != (int)v.size())
				usage(std::format("--core {}: not in,out,ps,instructions", v));
			dev.core = { in, out, ps, message };
		} else if (a == "--set")
			sets.push_back(v);
		else
			usage(std::format("unknown option {}", a));
	}
	if (k < 1 || spares < 0 || store < 1)
		usage("--replication at least 1, --spares at least 0, --store at least 1");
	dev.memory = (uint64_t)((mem_mib >= 0 ? mem_mib : node.memory_mib) * 1048576);
	dev.sock = node.sock;
	device::NetworkSpec net;
	net.core = dev.core;
	derive_times(set, net);
	set.n_ctx = data.n_ctx;
	set.chunk_len = data.tokens;
	for (const std::string &kv : sets) {
		const size_t eq = kv.find('=');
		if (eq == std::string::npos || !protocol::set_setting(set, kv.substr(0, eq), kv.substr(eq + 1)))
			usage(std::format("--set {}: no such setting, or not a value of it", kv));
	}
	const int G = data.S / data.P;
	const protocol::Layout layout = protocol::block_layout(G, data.P, G * data.P * k + spares, store);
	const device::Devices devices(dev);
	const uint64_t graph_cap = node.graph_cap_mib < 0 ? UINT64_MAX : (uint64_t)(node.graph_cap_mib * 1048576);
	const auto conditions = [&](const planning::Budget &b) {	// ... of the layers' division the budget makes
		return planning::conditions(planning::demands_of(data, layout, b.first, dev.gbs), layout, net, set, devices);
	};
	// the failure timeout, unless set, as the conditions leave it
	if (std::none_of(sets.begin(), sets.end(), [](const std::string &kv) { return kv.starts_with("failure_timeout_ms="); })) {
		const planning::Budget first = planning::layout_budget(data, layout, net, set, graph_cap, devices);
		set.failure_timeout_ms = planning::failure_timeout_ms(conditions(first), set.failure_timeout_ms, set.poll_ms, set.meet_ms);
	}
	const planning::Budget b = planning::layout_budget(data, layout, net, set, graph_cap, devices);
	std::println("plan: {} stages of {} shards, {} nodes, each storing {} shards", G, data.P, layout.N, store);
	print_settings(set);
	b.print(stdout);
	print_conditions(conditions(b));
	if (const std::string why = b.refusal(); !why.empty()) {
		std::println("plan: refused: {}", why);
		return 1;
	}
	return 0;
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 2;
}
