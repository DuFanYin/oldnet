// The node's invariants (NodeChecks): what must hold of a node after every event it handles. Whoever drives the node
// checks them (the simulation after each event); the node knows nothing of them. They read what the node shows
// (Node::assignment, Node::requests) into its facts (NodeObservation) and say what of them does not hold. None decides
// anything. Here too what a stall report says of a request (describe_wait).
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "protocol/node/node.h"

namespace protocol {

// What the invariants read of a node: where it is, and of each request what its things show
struct NodeObservation {
	int id = -1, home = -1;
	bool ready = false;
	Assignment::Weights weights_phase = Assignment::Weights::loading;
	int shard = -1, weights = -1;
	std::set<uint32_t> coordinators;	// the requests whose coordinator its device holds
	struct Request {
		bool has_request = false;	// the request itself, not only its name
		uint64_t attempt = 0;
		int32_t low_watermark = -1;
		bool over = false;
		bool kv_cache_held = false;
		int32_t kv_cache_done = -1;
		bool computing = false;
		int32_t computing_step = -1;
		size_t waits = 0, values = 0;	// values waited for; values held
		bool incoming = false;		// a value coming
		bool catching_up = false, caught_up = false;
	};
	std::map<uint32_t, Request> requests;
	std::set<uint32_t> pushing_kept;	// the requests pushing keeps something of (Pushing::requests_kept)
	std::set<uint32_t> policies_kept;	// ... the policies keep something of (Policies::requests_kept)
};
NodeObservation observe(const Node &n);

class NodeChecks {
public:
	// What does not hold of node n now, or of its facts f, one line each (none: everything does). It remembers what it saw
	// of each request before, for what must only grow.
	std::vector<std::string> check(const Node &n);
	std::vector<std::string> check(const NodeObservation &f);
	// a new life of the node: what was seen before does not count
	void restart() { seen.clear(); }

private:
	// of a request, what was seen last: its attempt, and the low watermark in it
	struct Seen {
		uint64_t attempt;
		int32_t low_watermark;
	};
	std::map<uint32_t, Seen> seen;	// by request
};

// where a request is at this node and what it waits for, for a node that tells of a stall
std::string describe_wait(const RequestDelivery &d);

}	// namespace protocol
