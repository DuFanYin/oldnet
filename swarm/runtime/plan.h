// The plan of a run (lab/rt.py writes it): the layout and its settings, the model, where each node
// listens, and the device it emulates. Every node and client of the run reads the same file.
//
//   model <gguf>             the model; every share is read from it
//   dir <path>               the run's directory: a node's storage is <dir>/n<id>/ (store.h)
//   layout <G> <P> <N>       G groups of P seats, N nodes (node n's home seat is n mod G*P)
//   store <c>                shares a node's storage holds at first: its home seat's and the next c - 1
//   leaf_size <n>            nodes on an access switch, in order (0: one switch)
//   set <name> <value>       a setting of the protocol core (swarm/core/layout.h, Settings)
//   ctx <n>                  the context a conversation's state holds
//   threads <n>              compute threads of a node
//   pad <ops> <sw> <GB/s>    emulating a slower CPU (model/pad.h)
//   multicast <port> <ttl> <loop>   a group's parts go to 239.193.0.(g + 1):port (port 0: no multicast)
//   storage_mbs <x>          reading a share from storage takes at least its bytes at this rate
//   netcopy_mbs <x>          copying a share from another node's storage, at this rate (0: at once)
//   node <id> <ip> <port>    one line per node, in order; TCP and UDP on the same port
//
// A client has an id >= N and is not in the plan: nodes learn its address from its datagrams.
#pragma once
#include <string>
#include <utility>
#include <vector>

#include "model/model.h"
#include "swarm/core/layout.h"

struct Plan {
	std::string model, dir;
	Layout lay;
	int ctx = 2048, threads = 1;
	double pad_ops = 0, pad_sw = 0, pad_bw = 0;
	int multicast_port = 0, multicast_ttl = 1;
	bool multicast_loop = false;
	double storage_mbs = 0, netcopy_mbs = 0;
	std::vector<std::pair<std::string, int>> addr;	// by node: ip, port
};

Plan read_plan(const std::string &path);

// what seat q holds of a model of n_layer layers and n_vocab rows of the head: group g's layers
// [n_layer g / G, n_layer (g + 1) / G), split over the group's P seats, rank k the k-th; the last
// group's rank k also rows [V k / P, V (k + 1) / P) of the head
Part seat_part(const Layout &lay, int q, int n_layer, int64_t n_vocab);

// group g's multicast address
std::string multicast_group(int g);
