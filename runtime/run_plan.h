// The plan of a run (src/experiments/run/ writes it): the layout, a node's link and the settings, the model, where
// each node listens, and the device it emulates. Every node and requester of the run reads the same file.
//
//   model <gguf>             the model; every shard is read from it
//   dir <path>               the run's directory: a node's storage is <dir>/n<id>/ (disk_storage.h)
//   layout <G> <P> <N>       G stages of P shards, N nodes (node n's home shard is n mod G*P)
//   division <F1,..>         the layers divided so: stages 1 to G - 1's first layers, rising (absent: the
//                            budget's division, model/cost/budget.h divide_layers; another one, to compare)
//   store <c>                shards a node's storage holds at first: its home shard and c - 1 more (Layout::
//                            set_domains)
//   set <name> <value>       a setting of the protocol (protocol/settings.h, Settings)
//   link_mbit <x>            a node's link, each way, Mbit/s: the device's network port (Link::mbit; absent: 100)
//   link_delay_ms <x>        from one node to another, one way, ms: the network's links between them (Link::delay_ms;
//                            absent: 0.4); with a core line, Link's core costs are its in and out
//   datagram_max <n>         the most bytes of data a message goes as a datagram with: the network's (Link::
//                            datagram_max; absent: 1200, one IP packet each of an MTU of 1500)
//   pace_link <0|1>          1: the network gives a node's link no rate of its own (a run on one host with no
//                            emulated links: the loopback), so the runtime paces what each sends at link_mbit, as the
//                            device's port would (endpoint.h); absent or 0: the network does (the emulator's tc netem)
//   n_ctx <n>                  the context a request's state holds (Settings::n_ctx)
//   memory <MiB>             a node's memory: a plan whose heaviest node's budget (runtime/node/budget.h) is more is
//                            refused before anything starts (absent: not said, nothing refused)
//   socket_max <rmem> <wmem> the device's limits on what one socket may ask for its buffers, bytes: its OS
//                            image's net.core.rmem_max and wmem_max (runtime/net.h, SocketLimits): a plan whose
//                            budget's buffers ask more is refused before anything starts, and no node forces
//                            a buffer beyond them (absent: not said, nothing refused)
//   break_sum <n>            a broken compute side, to check the checks: 1 the partial sums added in the
//                            reverse order (the same sum unless P > 2), 2 every number of the sum one
//                            unit in the last place up
//   threads <n>              compute threads of a node
//   pad <ops> <sw> <GB/s>    emulating a slower device (model/run/pad.h, base/device.h): its CPU (wall ns added per ns
//                            of what the work costs the host: graph ops, the rest) and its memory's bandwidth
//   cache_kib <n>            with a pad line: a core's cache on the device; what an op reads and writes that
//                            the step's ops before it did not leave there is read from the device's memory
//   core <in> <out> <per_s>  with a pad line: the device's one core's high work, wall ns (base/core.h, NodeCore): a
//                            message the protocol takes in, a datagram it sends, a second of its ticks; the protocol's
//                            events wait for it, and the compute is pushed back by it (absent: none charged)
//   products <cols> <n_used> <ns>   with a pad line: the host's cost of the products reading weights, made once
//   product <...>            for the run, for every node alike, before they started (model/run/pad.h, MatmulCosts:
//                            its lines); a node whose plan has none measures its own when it loads a shard
//   ops <cols> <over> <sw>   with a pad line: the host's cost of the other ops and of the work outside graphs, ns an
//   op <...>                 instruction, made with the products' (model/run/pad.h, OpCosts: its lines); needed (a
//                            node cannot measure it alone: steps of a shard of each stage)
//   calibrated <text>        where and how they were made: the CPU, its core's other thread, the clock (a node
//                            logs it)
//   graph_cap <MiB>|none     the most a node keeps of its steps' graphs (model/run/runner.h, graph_cap;
//                            absent: GRAPH_CAP, 16 MiB; none: no cap; 0 keeps none)
//   multicast <port> <ttl> <loop>   stage g's group, 239.193.0.(g + 1):port: its partial sums, the head's (needed
//                                   with more than one shard)
//   storage_mbs <x>          the device's storage: loading a shard from storage takes at least the bytes
//                            read at load (all but the tables) at this rate; a node sending shards it
//                            stores, all of each, reads them no faster either, all its fetches together;
//                            a checkpoint is written, or read back, no faster (runtime/node/disk_storage.h); and a step's
//                            table rows (model/tables.h) are read from it no faster
//   storage_ms <x>           the storage's latency: each of those reads and writes waits this long
//                            besides its bytes (a shard's load a read a tensor, a row a read)
//   fetch_mbs <x>            a shard fetched by another node goes no faster than this (for runs on one
//                            host with no emulated links; 0: as fast as the links let it)
//   node <id> <ip> <port> [<domain>]  one line per node, in order; TCP and UDP on the same port, its
//                            shard server (fetch.h) on port + 1000; domain: the access switch it is under
//                            (Layout::set_domains, which gives what each node stores; on every line or
//                            none: none, one domain)
//   log_t0 <ns>              the logs' times are since this CLOCK_MONOTONIC time: one origin for
//                            every process of a run on one host (absent: since each one started)
//   dilation <d>             the run is d times slower than its devices (docs/emulator.md, Time dilation): every
//                            process keeps the device's clock, d times slower than the host's from log_t0
//                            (base/clock.h, RunClock; needs log_t0; absent: 1, the host's clock)
//
// The endpoints (protocol/layout.h): node n listens where its node line says; the client endpoint of its device
// (Layout::client_of, N + n) at the same address, its port + CLIENT_PORT_OFFSET (plan_address); a requester (2N on) is
// not in the plan: nodes learn its address from its datagrams (endpoint.h).
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "base/device.h"
#include "protocol/layout.h"
#include "protocol/link.h"
#include "protocol/settings.h"
#include "runtime/net.h"

namespace runtime {

struct RunPlan {
	std::string model, dir;
	protocol::Layout lay;
	protocol::Link link;
	bool pace_link = false;			// the pace_link line
	protocol::Settings set;
	int threads = 1, break_sum = 0;
	base::Device dev;			// pad, cache_kib, core, storage_mbs and storage_ms lines
	std::vector<std::string> products;	// the products and product lines, as they are (a node reads them:
						// model/run/pad.h, MatmulCosts::parse)
	std::vector<std::string> ops;		// the ops and op lines, as they are (OpCosts::parse)
	std::string calibrated;		// the calibrated line's text
	int64_t graph_cap = -1;		// bytes (graph_cap line); below 0: the Runner's own; INT64_MAX: none
	std::vector<int> division;	// the division line's first layers of stages 1 to G - 1; empty: none
	uint64_t memory = 0;		// bytes (memory line); 0: not said
	SocketLimits sock;			// the socket_max line; 0: not said
	int multicast_port = 0, multicast_ttl = 1;
	bool multicast_loop = false;
	double fetch_mbs = 0;
	uint64_t log_t0 = 0;
	double dilation = 1;
	std::vector<std::pair<std::string, int>> addr;	// by node: ip, port
};

RunPlan read_plan(const std::string &path);

// A client endpoint's port, its node's + this (TCP and UDP; after the shard server's, FETCH_PORT_OFFSET, and the rows',
// ROWS_PORT_OFFSET: runtime/node/)
constexpr int CLIENT_PORT_OFFSET = 3000;

// endpoint e's address as the plan gives it: a node's, or the client endpoint of a node's device; false: a requester's
// (learnt) or no endpoint
bool plan_address(const RunPlan &p, int e, std::string &ip, int &port);

// stage g's multicast address
std::string multicast_group(int g);

}	// namespace runtime
