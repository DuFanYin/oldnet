// The plan of a run: one file that every node and every requester of the run reads, and experiments/run/ writes. Each
// line is a setting: its name, then its values. A requester is not in the plan: the nodes learn its address from its
// datagrams (udp_network.h).
#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "common/indexed_vector.h"
#include "device/devices.h"
#include "device/network.h"
#include "device/spec.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"

namespace runtime {

// Where an endpoint's UDP socket is bound.
struct EndpointAddress {
	std::string ip;
	uint16_t port = 0;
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
	common::IndexedVector<EndpointAddress> node_addresses;  // by node

	// stage <g> weights <bytes> tables <bytes> history <tokens> handoff <own> <added> handed <bytes> allreduces
	// [<own> <added>]..: the model's shape at stage g (StageShape; all 0). It follows from the model, which a
	// requester does not open (budget_lines).
	// With snapshots, `snapshot <bytes> <bytes a position>` comes before `allreduces`.
	protocol::ModelShape shape;
	// vocab <n>: how many tokens the model has, numbered from 0 (0: the plan does not say)
	int n_vocab = 0;
	// Whether each of these is a token of the model. If the plan does not say how many there are, each from 0 on
	// is. A node reads a row of the tables for each token, so a requester asks for no request with another.
	bool has_tokens(const std::vector<int32_t> &tokens) const;

	// link_up_mbit <x>, link_down_mbit <x>, link_delay_ms <x>, link_jitter_ms <x>, link_loss <x>: device/network.h
	// says what each is, and its default. What a datagram costs a core is the nominal device's `core` line
	device::NetworkSpec network;
	// set <name> <value>, n_ctx <n> (protocol/base/settings.h). The times that no line sets follow from the
	// network. How long the failure timeout has to be follows from the budget, which gives its `set` line
	// (budget_lines)
	protocol::Settings settings;
	bool is_timeout_set = false;  // a `set` line gives the failure timeout

	// The devices that the nodes stand for (device/spec.h). These lines say the nominal one. `device <name> <one of
	// these lines>` says what a kind of that name has other than it, a line each, anywhere in the plan.
	// - pad <ops> <sw> <GB/s>: its CPU and its memory's bandwidth. cache_kib <n>: a core's cache. A CPU needs both.
	// - core <in> <out> <instruction_ps> <message_instructions>: its core's high work (device/core.h). It needs a
	//   pad line.
	// - storage_mbs <x>, storage_ms <x>, storage_gb <x>: its storage's rate, latency and size.
	// - memory <MiB>, socket_max <rmem> <wmem>: a plan whose budget needs more is refused before anything starts.
	device::Devices devices;
	// products, product, ops and op lines: what the host takes for the work that the devices are charged by,
	// measured once for a run (HostCosts::parse, runtime/emulated/host_costs.h). A pad line needs them.
	std::vector<std::string> cost_lines;
	// calibrated <text>: where and how they were measured, for the log
	std::string calibrated;

	int threads = 1;  // threads <n>: the threads a node computes with
	// graph_cap <MiB>|none: the most a node keeps of its steps' graphs, in bytes (the compute node's cap). None: no
	// cap
	std::optional<uint64_t> graph_cap = device::compute_node.graph_cap_bytes();
	// division <F1,..>: the first layers of stages 1 to G - 1, rising. Empty: the budget divides the layers
	std::vector<int> division;

	// log_t0 <ns>: the time of CLOCK_MONOTONIC from which the logs count (0: from each process's start)
	uint64_t log_t0 = 0;
	// dilation <d>: the run goes d times slower than its devices would (device/clock.h). It needs log_t0
	double dilation = 1;
};

// Throws a runtime_error that says what is wrong with the plan.
RunPlan read_plan(const std::string &path);

}  // namespace runtime
