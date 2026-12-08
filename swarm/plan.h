// The plan of a run (lab/plan.py writes it): which node holds what and where it listens, and
// what follows for one node: where its messages go.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "model/model.h"

struct NodeSpec {
	int id = 0, port = 0;
	std::string ip;
	Part part;		// layers and rows of the output head; with split layers part.P and part.rank
	int group = -1;		// split layers: the group of nodes sharing a range of layers
	int copy = 0;		// copies (docs/survival.md): which copy of its seat it starts as
	int leaf = 0;		// the access switch it hangs off (sim/network.py; 0 for a star)
};

// plan file: "model <path>", "ctx <n>", "threads <n>", "trace <dir>", "pad <ops> <sw> <wall GB/s>",
// "multicast <port>", the copies' keys below, and one line per node in order: "node <id> <ip> <port>
// [leaf <l>] [layers <first> <last>] [head <row lo> <row hi>] [split <group> <rank> <P>] [copy <k>]". The nodes with layers come first and pass the hidden state along;
// the last of them sends the last position's state to every node with rows of the head (or holds
// the whole head itself), and those send their best token to node 0.
// With split layers (the design notes) every node has "split": groups of P nodes in
// order, each group a range of layers split over its nodes, which sum their partial results twice
// a layer; rank r of a group passes the hidden state to rank r of the next; the last group's nodes
// hold the rows of the head and send their best token to node 0, which orders group 0's steps.
// "multicast <port>": a group's nodes send their partial results to multicast_group(group):port
// when they fit a datagram (the design notes), else to each node over TCP.
// Copies (split layers, docs/survival.md): a seat is what one node of the plan without copies holds
// (a split group's rank); the nodes of copy 0 come first, one per seat, then "copy <k>" for k = 1,
// 2, ...: node k * seats + s starts as a copy of seat s. Who holds a seat later is the nodes' view
// (view.h), not the plan. "beat <wall ms>": heartbeats; "store <c>": the node of seat s stores the
// shares of s .. s + c - 1; "storage <wall MB/s>", "netcopy <wall MB/s>": reading a share from
// storage, copying one over the network; "target <r>": hot copies a seat should have.
struct Plan {
	std::string model, trace_dir;
	int ctx = 2048, threads = 1;
	double pad_ops = 0, pad_sw = 0;	// "pad <ops> <sw> <GB/s>": emulating a slower CPU (CpuPad ops, sw,
	double pad_bw = 0;		// bw; sw also for sending and receiving messages)
	int multicast_port = 0;		// 0: partial results over TCP only
	std::vector<NodeSpec> nodes;
	int seats = 0, copies = 1;	// the nodes of copy 0; nodes per seat at the start
	double beat_ms = 100;		// a heartbeat every this many ms, wall clock
	int store = 1;			// shares a node stores at first: its seat's and the next store - 1
	double storage_mbs = 0;		// reading a share from storage takes at least its bytes at this rate
					// (wall MB/s; 0: as fast as it loads)
	double netcopy_mbs = 0;		// copying a share to another node's storage (wall MB/s; 0: at once)
	int target = 0;			// hot copies a seat should have (0: the plan's copies)
};

Plan read_plan(const std::string &path);

// the multicast address of split group g: 239.193.0.0 + g + 1, in the organisation-local scope
std::string multicast_group(int g);

// Where a seat's messages go, from the roles, as seats (the node doing a seat's work is looked up
// in the view when sending). A pipeline is groups of one seat: no followers, and its last seat with
// layers sends the state to the seats with rows of the head.
struct Links {
	int P = 1, rank = 0;		// split layers: seats per group, this seat's place in its group
	int next = -1;			// the seat that gets the hidden state after this seat's layers
	std::vector<int> heads;		// the seats with rows of the head this seat sends the last state to
	std::vector<int> followers;	// seat 0 with split layers: the rest of group 0, which step the
					// sequences in the owner's order (requests, MSG_STEP, ends)
	bool follower = false;		// one of seat 0's followers
	int n_heads = 0;		// the seats with rows of the head (the owner takes the best of their tokens)
};

// Seat q's links, the plan checked first against the model (its layers and output rows): the
// layers in order over the seats with layers, the rows of the head in order. A pipeline: the seats
// with layers first, then seats with rows of the head only (or the last seat with layers holds all
// rows). Split layers: groups of P seats (seat = group * P + rank) with the same layers, the last
// group's holding the rows in rank order.
Links plan_links(const Plan &plan, int q, int n_layer, int64_t n_vocab, bool has_layers, bool has_head);
