// The plan of a run (engine/plan.py writes it): which node holds what and where it listens, and
// what follows for one node: where its messages go.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "model.h"

struct NodeSpec {
	int id = 0, port = 0;
	std::string ip;
	Part part;		// layers and rows of the output head; with split layers part.P and part.rank
	int group = -1;		// split layers: the group of nodes sharing a range of layers
	int copy = 0;		// copies (the design notes): which copy of its position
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
// Copies (split layers, the design notes): a position is what one node of the plan
// without copies holds (a split group's rank); the nodes of copy 0 come first, one per position,
// then "copy <k>" for k = 1, 2, ...: node k * positions + s starts as a copy of position s. Who
// holds a position later is the nodes' view (view.h), not the plan. "beat <wall ms>": heartbeats;
// "store <c>": node of position s stores the shares of s .. s + c - 1; "storage <wall MB/s>",
// "netcopy <wall MB/s>": reading a share from storage, copying one over the network; "target <r>":
// hot copies a position should have.
struct Plan {
	std::string model, trace_dir;
	int ctx = 2048, threads = 1;
	double pad_ops = 0, pad_sw = 0;	// "pad <ops> <sw> <GB/s>": emulating a slower CPU (CpuPad ops, sw,
	double pad_bw = 0;		// bw; sw also for sending and receiving messages)
	int multicast_port = 0;		// 0: partial results over TCP only
	std::vector<NodeSpec> nodes;
	int positions = 0, copies = 1;	// the nodes of copy 0; nodes per position
	double beat_ms = 100;		// heartbeats between a position's nodes, wall clock
	int store = 1;			// shares a node stores at first: its position's and the next store - 1
	double storage_mbs = 0;		// reading a share from storage takes at least its bytes at this rate
					// (wall MB/s; 0: as fast as it loads)
	double netcopy_mbs = 0;		// copying a share to another node's storage (wall MB/s; 0: at once)
	int target = 0;			// hot copies a position should have (0: the plan's copies)
};

Plan read_plan(const std::string &path);

// the multicast address of split group g: 239.193.0.0 + g + 1, in the organisation-local scope
std::string multicast_group(int g);

// Where one node's messages go, from the roles, as positions (a node id without copies; the node
// doing a position's work is looked up when sending). A pipeline is groups of one node: no peers,
// no followers, and its last node with layers sends the state to the nodes with rows of the head.
struct Links {
	int pos = 0, copy = 0;		// this node's position, and which copy of it it is
	std::vector<int> copies;	// the other nodes holding its position
	int P = 1, rank = 0;		// split layers: nodes per layer, this node's place in its group
	int next = -1;			// the node that gets the hidden state after this node's layers
	std::vector<int> heads;		// the nodes with rows of the head this node sends the last state to
	std::vector<int> peers;		// split layers: the other nodes of its group
	std::vector<int> followers;	// node 0 with split layers: the rest of group 0, which steps the
					// sequences in node 0's order (requests, MSG_STEP, ends)
	bool follower = false;		// one of node 0's followers
	int n_heads = 0;		// the nodes with rows of the head (node 0 takes the best of their tokens)
};

// Node id's links (a copy's: its position's), the plan checked first against the model (its
// layers and output rows): the layers in order over the nodes with layers, the rows of the head in
// order. A pipeline: the nodes with layers first, then nodes with rows of the head only (or the
// last node with layers holds all rows). Split layers: groups of P positions (position = group * P
// + rank) with the same layers, the last group's holding the rows in rank order.
Links plan_links(const Plan &plan, int id, int n_layer, int64_t n_vocab, bool has_layers, bool has_head);
