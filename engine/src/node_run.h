// The pipeline's plan and one node of it.
#pragma once
#include <string>
#include <vector>

struct NodeSpec {
	int id = 0, port = 0, first = 0, last = 0;
	std::string ip;
};

// plan file: "model <path>", "ctx <n>", "threads <n>", "trace <dir>", and one line per node in
// order: "node <id> <ip> <port> <first layer> <last layer>". Node i passes to node (i + 1) mod N.
struct Plan {
	std::string model, trace_dir;
	int ctx = 2048, threads = 1;
	std::vector<NodeSpec> nodes;
};

Plan read_plan(const std::string &path);
int run_node(const Plan &plan, int id);
