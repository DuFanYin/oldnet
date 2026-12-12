// The plan of a run (experiments/run/ writes it): the layout and its settings, the model, where each node
// listens, and the device it emulates. Every node and client of the run reads the same file.
//
//   model <gguf>             the model; every shard is read from it
//   dir <path>               the run's directory: a node's storage is <dir>/n<id>/ (store.h)
//   layout <G> <P> <N>       G stages of P shards, N nodes (node n's home shard is n mod G*P)
//   store <c>                shards a node's storage holds at first: its home shard and the next c - 1
//   set <name> <value>       a setting of the protocol (protocol/settings.h, Settings)
//   ctx <n>                  the context a request's state holds (Settings::ctx)
//   break_sum <n>            a broken compute side, to check the checks: 1 the partial sums added in the
//                            reverse order (the same sum unless P > 2), 2 every number of the sum one
//                            unit in the last place up
//   threads <n>              compute threads of a node
//   pad <ops> <sw> <GB/s> [sleep]   emulating a slower device (model/pad.h, base/device.h): its CPU (wall
//                            ns added per ns of a host thread's CPU: graph ops, the rest) and its memory's
//                            bandwidth; padding spun, or slept
//   cache_kib <n>            with a pad line: a core's cache on the device; an op on more data reads it from
//                            the device's memory
//   graph_cap <MiB>|none     the most a node keeps of its steps' graphs (model/runner.h, graph_cap;
//                            absent: GRAPH_CAP, 16 MiB; none: no cap; 0 keeps none)
//   multicast <port> <ttl> <loop>   a stage's partial sums go to 239.193.0.(g + 1):port (needed when P > 1)
//   storage_mbs <x>          the device's storage: loading a shard from storage takes at least the bytes
//                            read at load (all but the tables) at this rate; a node sending shards it
//                            stores, all of each, reads them no faster either, all its fetches together;
//                            a checkpoint is written, or read back, no faster (runtime/store.h); and a
//                            step's table rows (model/tables.h) are read from it no faster
//   storage_ms <x>           the storage's latency: each of those reads and writes waits this long
//                            besides its bytes (a shard's load a read a tensor, a row a read)
//   fetch_mbs <x>            a shard fetched by another node goes no faster than this (for runs on one
//                            host with no emulated links; 0: as fast as the links let it)
//   node <id> <ip> <port> [<leaf>]  one line per node, in order; TCP and UDP on the same port, its
//                            shard server (fetch.h) on port + 1000; leaf: the access switch it is under
//                            (Layout::leaf; on every line or none: none, one switch)
//   log_t0 <ns>              the logs' times are since this CLOCK_MONOTONIC time: one origin for
//                            every process of a run on one host (absent: since each one started)
//
// A client has an id >= N and is not in the plan: nodes learn its address from its datagrams.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "base/device.h"
#include "protocol/layout.h"

struct Plan {
	std::string model, dir;
	Layout lay;
	int threads = 1, break_sum = 0;
	Device dev;			// pad, cache_kib, storage_mbs and storage_ms lines
	int64_t graph_cap = -1;		// bytes (graph_cap line); below 0: the Runner's own; INT64_MAX: none
	int multicast_port = 0, multicast_ttl = 1;
	bool multicast_loop = false;
	double fetch_mbs = 0;
	uint64_t log_t0 = 0;
	std::vector<std::pair<std::string, int>> addr;	// by node: ip, port
};

Plan read_plan(const std::string &path);

// stage g's multicast address
std::string multicast_group(int g);
