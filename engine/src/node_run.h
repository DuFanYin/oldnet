// The pipeline's plan and one node of it.
#pragma once
#include <string>
#include <vector>

#include "model.h"

struct NodeSpec {
	int id = 0, port = 0;
	std::string ip;
	Part part;		// layers and rows of the output head; with split layers part.P and part.rank
	int group = -1;		// split layers: the group of nodes sharing a range of layers
};

// plan file: "model <path>", "ctx <n>", "threads <n>", "trace <dir>", "pad <ops> <sw> <wall GB/s>", and one line per node in
// order: "node <id> <ip> <port> [layers <first> <last>] [head <row lo> <row hi>]
// [split <group> <rank> <P>]". The nodes with layers come first and pass the hidden state along;
// the last of them sends the last position's state to every node with rows of the head (or holds
// the whole head itself), and those send their best token to node 0.
// With split layers (the design notes) every node has "split": groups of P nodes in
// order, each group a range of layers split over its nodes, which sum their partial results twice
// a layer; rank r of a group passes the hidden state to rank r of the next; the last group's nodes
// hold the rows of the head and send their best token to node 0, which orders group 0's steps.
struct Plan {
	std::string model, trace_dir;
	int ctx = 2048, threads = 1;
	double pad_ops = 0, pad_sw = 0;	// "pad <ops> <sw> <GB/s>": emulating a slower CPU (Runner::pad_ops,
	double pad_bw = 0;		// pad_sw, pad_bw; pad_sw also for sending and receiving messages)
	std::vector<NodeSpec> nodes;
};

Plan read_plan(const std::string &path);
int run_node(const Plan &plan, int id);
