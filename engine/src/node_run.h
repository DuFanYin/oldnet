// The pipeline's plan and one node of it.
#pragma once
#include <string>
#include <vector>

#include "model.h"

struct NodeSpec {
	int id = 0, port = 0;
	std::string ip;
	Part part;		// layers and rows of the output head
};

// plan file: "model <path>", "ctx <n>", "threads <n>", "trace <dir>", and one line per node in
// order: "node <id> <ip> <port> [layers <first> <last>] [head <row lo> <row hi>]". The nodes with
// layers come first and pass the hidden state along; the last of them sends the last position's
// state to every node with rows of the head (or holds the whole head itself), and those send
// their best token to node 0.
struct Plan {
	std::string model, trace_dir;
	int ctx = 2048, threads = 1;
	std::vector<NodeSpec> nodes;
};

Plan read_plan(const std::string &path);
int run_node(const Plan &plan, int id);
