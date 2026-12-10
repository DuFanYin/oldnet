// The plan of a run (lab/rt.py writes it): the layout and its settings, the model, where each node
// listens, and the device it emulates. Every node and client of the run reads the same file.
//
//   model <gguf>             the model; every share is read from it
//   dir <path>               the run's directory: a node's storage is <dir>/n<id>/ (store.h)
//   layout <G> <P> <N>       G groups of P seats, N nodes (node n's home seat is n mod G*P)
//   store <c>                shares a node's storage holds at first: its home seat's and the next c - 1
//   leaf_size <n>            nodes on an access switch, in order (0: one switch)
//   set <name> <value>       a setting of the protocol core (swarm/core/layout.h, Settings)
//   ctx <n>                  the context a conversation's state holds (Settings::ctx)
//   break_sum <n>            a broken compute side, to check the checks: 1 the parts added in the
//                            reverse order (the same sum unless P > 2), 2 the sum's first number one
//                            unit in the last place up
//   threads <n>              compute threads of a node
//   pad <ops> <sw> <GB/s>    emulating a slower CPU (model/pad.h)
//   multicast <port> <ttl> <loop>   a group's parts go to 239.193.0.(g + 1):port (needed when P > 1)
//   storage_mbs <x>          reading a share from storage takes at least the bytes read at load (all
//                            but the lazy tensors, read on demand) at this rate; a node sending a
//                            share it stores, all of it, reads it no faster either
//   netcopy_mbs <x>          a share copied to another node goes no faster than this (for runs on one
//                            host with no emulated links; 0: as fast as the links let it)
//   node <id> <ip> <port>    one line per node, in order; TCP and UDP on the same port, its share
//                            server (copy.h) on port + 1000
//   log_t0 <ns>              the logs' times are since this CLOCK_MONOTONIC time: one origin for
//                            every process of a run on one host (absent: since each one started)
//
// A client has an id >= N and is not in the plan: nodes learn its address from its datagrams.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "swarm/core/layout.h"

struct Plan {
	std::string model, dir;
	Layout lay;
	int threads = 1, break_sum = 0;
	double pad_ops = 0, pad_sw = 0, pad_bw = 0;
	int multicast_port = 0, multicast_ttl = 1;
	bool multicast_loop = false;
	double storage_mbs = 0, netcopy_mbs = 0;
	uint64_t log_t0 = 0;
	std::vector<std::pair<std::string, int>> addr;	// by node: ip, port
};

Plan read_plan(const std::string &path);

// group g's multicast address
std::string multicast_group(int g);
