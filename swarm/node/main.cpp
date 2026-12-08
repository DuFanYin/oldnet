// swarm-node: one node of a run (lab/run.py starts them).
//
//   swarm-node --plan <file> --id <i>
#include <cstdlib>
#include <string>

#include "model/util.h"
#include "swarm/node/node.h"

int main(int argc, char **argv)
{
	std::string plan;
	int id = -1;
	for (int i = 1; i + 1 < argc; i += 2) {
		const std::string a = argv[i];
		if (a == "--plan")
			plan = argv[i + 1];
		else if (a == "--id")
			id = atoi(argv[i + 1]);
	}
	if (plan.empty() || id < 0)
		die("usage: swarm-node --plan <file> --id <node>");
	return run_node(read_plan(plan), id);
}
