// The request's coordinator's role, as this node takes it over and holds it (CoordinatorRole, coordinator_role.cpp; protocol/succession.h;
// docs/protocol.md, "The coordinator's role"): whether it can take the role over, what its device's coordinator starts from
// (every node may become its coordinator, so every node needs the request itself: Pulling::pull_request), and whether its
// coordinator steps down for one before it in the order. A rule: it holds no KV cache, reads a request's things and where
// the node is, and sends nothing; the core takes the role over and gives it up, in its order (Node).
#pragma once
#include <cstdint>

#include "protocol/io.h"
#include "protocol/node/assignment/assignment.h"
#include "protocol/node/membership/node_context.h"
#include "protocol/node/request/node_request.h"

namespace protocol {

class CoordinatorRole {
public:
	CoordinatorRole(const NodeContext &node, const Assignment &assignment) : node(node), assignment(assignment) {}

	// TakeOver's guard: a request this node has whole (it can be its coordinator), not over, whose coordinator its device
	// does not hold. When, once it holds, is the scheduling's policy (Policies::take_over_due)
	bool can_take_over(const NodeRequest &c) const;
	// what its device's coordinator starts from: what this node has of the request (every node has it)
	CoordinatorStart start(const NodeRequest &c) const;
	// A coordinator's poll from `src`, before this node's own in the order: this node's coordinator steps down for it
	bool steps_down_to(const NodeRequest &c, int src) const;

private:
	const NodeContext &node;
	const Assignment &assignment;
};

}	// namespace protocol
