// The plan of a run (experiments/run/ writes it), one file that every node and requester of the run reads: a line a
// setting, its name and then its values. Each field of RunPlan names its lines and what holds without them. A
// requester (endpoint 2N on) is not in the plan: nodes learn its address from its datagrams (endpoint.h).
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "device/spec.h"
#include "protocol/layout.h"
#include "protocol/link.h"
#include "protocol/settings.h"
#include "runtime/net.h"

namespace runtime {

struct RunPlan {
	std::string model;		// model <gguf>: every shard is read from it
	std::string dir;		// dir <path>: node n's storage is <dir>/n<n>/ (disk_storage.h)
	// layout <G> <P> <N>: G stages of P shards, N nodes, node n's home shard n mod G*P; store <c>: shards a node's
	// storage holds at first, its home shard and c - 1 more; node <id> <ip> <port>: a line a node, in order, TCP and
	// UDP on the port
	protocol::Layout layout;
	// link_up_mbit <x> (20), link_down_mbit <x> (100), link_delay_ms <x> (20), datagram_max <n> (1200): a node's link
	// up and down, a message's delay from one node to another, the most bytes of data a message goes as a datagram with
	// (protocol/link.h)
	protocol::Link link;
	bool pace_link = false;			// pace_link 1: the runtime paces what a node sends at link_up_mbit
	protocol::Settings set;			// set <name> <value>, n_ctx <n> (protocol/settings.h)
	int threads = 1;			// threads <n>: a node's compute threads
	// the device each node emulates (device/spec.h; device_lines): pad <ops> <sw> <GB/s> its CPU and memory, cache_kib
	// <n> a core's cache, core <in> <out> <instruction_ps> <message_instructions> its core's high work (device/core.h,
	// CoreCosts; both with a pad line), memory <MiB> and socket_max <rmem> <wmem> (a plan whose budget asks more is
	// refused before anything starts), storage_mbs <x>, storage_ms <x>
	device::DeviceSpec dev;
	// products <cols> <n_used> <ns> and product lines, ops <cols> <over> <sw> and op lines: the host's costs, made
	// once for the run (calibrate; model/run/host_costs.h, MatmulCosts and OpCosts), as they are; with a pad line
	std::vector<std::string> products;
	std::vector<std::string> ops;
	std::string calibrated;		// calibrated <text>: where and how the costs were made (a node logs it)
	int64_t graph_cap = -1;		// graph_cap <MiB>|none, bytes: below 0 the Runner's own; INT64_MAX none
	std::vector<int> division;	// division <F1,..>: stages 1 to G - 1's first layers, rising; empty: the budget's
	double fetch_mbs = 0;		// fetch_mbs <x>: a shard fetched from another node goes no faster (0: no limit)
	uint64_t log_t0 = 0;		// log_t0 <ns>: the logs' times are since this CLOCK_MONOTONIC time (0: each start)
	double dilation = 1;		// dilation <d>: the run d times slower than its devices (device/clock.h; needs log_t0)
	std::vector<std::pair<std::string, int>> addr;	// by node: ip, port (node lines)
};

RunPlan read_plan(const std::string &path);

// A device's lines of a plan, as read_plan reads them: if its CPU is emulated, its CPU and memory (pad, at host_ghz, the
// clock the run's host cores hold; 0: the one its core costs were measured at), its cache and its core (core false: not
// charged); its storage, its socket limits (the machine's own where it says none), a node's memory and graph cap; and the
// network's link (device/network.h). What experiments/run copies into a plan (model-info --device).
std::vector<std::string> device_lines(const device::DeviceFacts &d, double host_ghz, bool core);

// A coordinator endpoint's port, its node's + this (TCP and UDP; after the shard server's, fetch_port_offset, and the rows',
// rows_port_offset: runtime/node/)
constexpr int coordinator_port_offset = 3000;

// endpoint e's address as the plan gives it: a node's, or the coordinator endpoint of a node's device; false: a requester's
// (learnt) or no endpoint
bool plan_address(const RunPlan &p, int e, std::string &ip, int &port);

}	// namespace runtime
