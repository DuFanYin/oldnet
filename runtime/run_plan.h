// The plan of a run, one file that every node and every requester of the run reads. experiments/run/ writes it. Each
// line is a setting: its name, then its values. A requester is not in the plan: the nodes learn its address from its
// datagrams (udp_network.h).
#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "device/devices.h"
#include "device/network.h"
#include "device/spec.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"

namespace runtime {

// Where an endpoint's UDP socket is bound.
struct EndpointAddress {
	std::string ip;
	int port = 0;
};

// What a plan says. Each field names its lines, and says what holds without them.
struct RunPlan {
	// model <gguf>: the file that every shard is read from
	std::string model;
	// dir <path>: node n keeps its storage in <path>/n<n>/ (node/disk_storage.h)
	std::string dir;

	// layout <G> <P> <N>: G stages of P shards, and N nodes
	// shards_per_node <c>: how many shards a node's storage holds at first, its home shard among them (1)
	// tables <g,..>|none: the stages whose layers read a table (stage 0)
	protocol::Layout layout;
	// node <id> <ip> <port> [<device>], a line a node: its UDP socket, and its kind of device (the nominal one)
	std::vector<EndpointAddress> node_addresses;  // by node

	// stage <g> weights <bytes> tables <bytes> history <tokens> handoff <own> <added> handed <bytes> allreduces
	// [<own> <added>]..: the model's shape at stage g (StageShape; all 0). It follows from the model, which a
	// requester does not open. So the plan says it (budget_lines)
	protocol::ModelShape shape;
	// vocab <n>: how many tokens the model has, numbered from 0 (0: the plan does not say)
	int n_vocab = 0;
	// Whether each of these is a token of the model. If the plan does not say how many there are, each from 0 on
	// is. A node reads a row of the tables for each token, so a requester asks for no request with another.
	bool has_tokens(const std::vector<int32_t> &tokens) const;

	// link_up_mbit <x>, link_down_mbit <x>, link_delay_ms <x>, link_jitter_ms <x>, link_loss <x>: device/network.h
	// says what each is, and its default. What a datagram costs a core is the nominal device's `core` line
	device::NetworkSpec network;
	// set <name> <value>, n_ctx <n> (protocol/base/settings.h). The times that no line sets follow from the network
	protocol::Settings settings;

	// The devices that the nodes stand for (device/spec.h). These lines say the nominal one. `device <name> <one of
	// these lines>` says what a kind of that name has other than it, a line each, anywhere in the plan.
	// - pad <ops> <sw> <GB/s>: its CPU and its memory's bandwidth. cache_kib <n>: a core's cache. A CPU needs both
	// - core <in> <out> <instruction_ps> <message_instructions>: its core's high work (device/core.h). It needs a
	// pad
	//   line
	// - storage_mbs <x>, storage_ms <x>, storage_gb <x>: its storage's rate, latency and size
	// - memory <MiB>, socket_max <rmem> <wmem>: a plan whose budget needs more is refused before anything starts
	device::Devices devices;
	// products, product, ops and op lines: what the host takes for the work that the devices are charged by. They
	// are measured once for a run (calibrate), and read by HostCosts::parse (runtime/emulated/host_costs.h). A pad
	// line needs them
	std::vector<std::string> cost_lines;
	// calibrated <text>: where and how they were measured, for the log
	std::string calibrated;

	int threads = 1;  // threads <n>: the threads a node computes with
	// graph_cap <MiB>|none: how much a node keeps of its steps' graphs, in bytes. Below 0: the Runner's own cap.
	// INT64_MAX: none
	int64_t graph_cap = -1;
	// division <F1,..>: the first layers of stages 1 to G - 1, rising. Empty: the budget divides the layers
	std::vector<int> division;

	// log_t0 <ns>: the time of CLOCK_MONOTONIC from which the logs count (0: from each process's start)
	uint64_t log_t0 = 0;
	// dilation <d>: the run goes d times slower than its devices would (device/clock.h). It needs log_t0
	double dilation = 1;
};

// Throws a runtime_error that says what is wrong with the plan.
RunPlan read_plan(const std::string &path);

// The first layers of the stages after the first, as a `division` line gives them: "F1,F2,..", each at least 1, rising.
// Nothing if the text is not that.
std::optional<std::vector<int>> parse_division(std::string_view text);

// The lines of a plan that say this device and the default network. experiments/run copies them into a plan (model-info
// --device). host_ghz: the frequency that the run's host cores hold, which its CPU is slowed against (0: the one that
// the core's costs were measured at). is_core_charged: whether there is a core line. Where the device says no socket
// limits, they are this machine's.
std::vector<std::string> device_lines(const device::DeviceFacts &facts, double host_ghz, bool is_core_charged);

}  // namespace runtime
