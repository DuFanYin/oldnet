// The plan of a run (experiments/run/ writes it), one file that every node and requester of the run reads: a line a
// setting, its name and then its values. Each field of RunPlan names its lines and what holds without them. A
// requester (endpoint N on) is not in the plan: nodes learn its address from its datagrams (endpoint.h).
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "device/devices.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "runtime/net.h"

namespace runtime {

struct RunPlan {
	std::string model;  // model <gguf>: every shard is read from it
	std::string dir;    // dir <path>: node n's storage is <dir>/n<n>/ (disk_storage.h)
	// layout <G> <P> <N>: G stages of P shards, N nodes, node n's home shard n mod G*P; shards_per_node <c>: shards
	// a node's storage holds at first, its home shard and c - 1 more; node <id> <ip> <port> [<device>]: node id's
	// endpoint, a UDP socket, and the kind of device it is (below; none: the nominal one); tables <g,..>|none: the
	// stages whose layers read a table (Layout::table_stages; no line: stage 0)
	protocol::Layout layout;
	// stage <g> weights <bytes> history <tokens> handoff <own> <added> allreduces [<own> <added>]..: the model's
	// shape on the layout, stage g's (protocol::ModelShape::StageShape; no line: none of each). The model's, which
	// a requester does not open: so a plan says it (budget_lines)
	protocol::ModelShape shape;
	// vocab <n>: how many tokens the model has, numbered from 0 (no line: not said); said by the plan as the shape
	// is
	int n_vocab = 0;
	// Whether each of these is a token of the model (n_vocab not said: any from 0 on is taken): a requester asks
	// for no request with another, for a node reads a row of the tables for each
	bool has_tokens(const std::vector<int32_t> &tokens) const;
	// link_up_mbit <x> (20), link_down_mbit <x> (100), link_delay_ms <x> (20), link_jitter_ms <x> (2), link_loss
	// <x> (0.001): a node's link up and down, a datagram's delay from one node to another and its jitter, the
	// datagrams lost (the network's: device/network.h); its core's costs are the device's (core)
	device::NetworkSpec net;
	protocol::Settings set;  // set <name> <value>, n_ctx <n> (protocol/base/settings.h)
	int threads = 1;         // threads <n>: a node's compute threads
	// the devices the nodes emulate (device/spec.h; device_lines): pad <ops> <sw> <GB/s> its CPU and memory,
	// cache_kib <n> a core's cache, core <in> <out> <instruction_ps> <message_instructions> its core's high work
	// (device/core.h, CoreCosts; both with a pad line), memory <MiB>, socket_max <rmem> <wmem> and storage_gb <x>
	// (a plan whose budget asks more is refused before anything starts), storage_mbs <x>, storage_ms <x>. These
	// lines say the nominal device, every node's that is not said to be of another kind (device/devices.h); device
	// <name> <one of these lines> says what a kind of that name has other than it, a line each, wherever in the
	// plan they are
	device::Devices devices;
	// products <cols> <n_used> <ns> and product lines, ops <cols> <over> <sw> and op lines: the host's costs, made
	// once for the run (calibrate; model/run/host_costs.h, MatmulCosts and OpCosts), as they are; with a pad line
	std::vector<std::string> products;
	std::vector<std::string> ops;
	std::string calibrated;     // calibrated <text>: where and how the costs were made (a node logs it)
	int64_t graph_cap = -1;     // graph_cap <MiB>|none, bytes: below 0 the Runner's own; INT64_MAX none
	std::vector<int> division;  // division <F1,..>: stages 1 to G - 1's first layers, rising; empty: the budget's
	uint64_t log_t0 = 0;        // log_t0 <ns>: the logs' times are since this CLOCK_MONOTONIC time (0: each start)
	double dilation = 1;  // dilation <d>: the run d times slower than its devices (device/clock.h; needs log_t0)
	std::vector<std::pair<std::string, int>> addr;  // by node: ip, port (node lines)
};

RunPlan read_plan(const std::string &path);

// A device's lines of a plan, as read_plan reads them: if its CPU is emulated, its CPU and memory (pad, at host_ghz,
// the clock the run's host cores hold; 0: the one its core costs were measured at), its cache and its core (core false:
// not charged); its storage, its socket limits (the machine's own where it says none), a node's memory and graph cap;
// and the network's link (device/network.h). What experiments/run copies into a plan (model-info --device).
std::vector<std::string> device_lines(const device::DeviceFacts &d, double host_ghz, bool core);

// endpoint e's address as the plan gives it: a node's; false: a requester's (learnt) or no endpoint
bool plan_address(const RunPlan &p, int e, std::string &ip, int &port);

}  // namespace runtime
