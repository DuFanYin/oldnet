// The node's invariants (NodeChecks): what must hold of a node after every event it handles. Whoever drives the node
// checks them (the simulation after each event, the tests where they build a state); the node knows nothing of them.
// They read the node as the simulation does, through what it shows (Node::membership, Node::requests), and say what
// does not hold. None decides anything. Here too what a stall report says of a request (describe_wait).
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "protocol/node/node.h"

namespace protocol {

class NodeChecks {
public:
	// What does not hold of node n now, one line each (none: everything does). It remembers what it saw of each request
	// before, for what must only grow.
	std::vector<std::string> check(const Node &n);
	// a new life of the node: what was seen before does not count
	void restart() { seen.clear(); }

private:
	// of a request, what was seen last: its attempt, and the window in it
	struct Seen {
		uint64_t attempt;
		int32_t window;
	};
	std::map<uint32_t, Seen> seen;	// by request
};

// where a request is at this node and what it waits for, for a node that tells of a stall
std::string describe_wait(const NodeRequest &c);

}	// namespace protocol
