// The request's coordinator's role, as this node takes it over and holds it (CoordinatorRole, coordinator_role.cpp; protocol/succession.h;
// docs/protocol.md, "The coordinator's role"): whether it takes the role over now, what its device's coordinator starts from, of
// whom it pulls the request it lacks (every node may become its coordinator, so every node needs it), and whether its coordinator
// steps down for one before it in the order. A rule: it holds no KV cache, reads a request's things and where the node is, and
// sends nothing; the core takes the role over, gives it up and pulls, in its order (Node).
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

#include "protocol/io.h"
#include "protocol/link.h"
#include "protocol/node/assignment/assignment.h"
#include "protocol/node/membership/node_context.h"
#include "protocol/node/kv_cache/kv_cache_chain.h"

namespace protocol {

class CoordinatorRole {
public:
	CoordinatorRole(const NodeContext &node, const Link &link, const Assignment &assignment) : node(node), link(link), assignment(assignment) {}

	// A request this node has whole (it can be its coordinator), not over, whose coordinator its device does not hold: due to
	// be taken over now (RequestCoordinators::takes_over, judged every tick; spare: whether this node can be spared from its
	// shard, the core's Assignment::spare)
	bool due(KvCacheRequest &c, const std::function<bool()> &spare) const;
	// what its device's coordinator starts from: what this node has of the request (every node has it)
	CoordinatorStart start(const KvCacheRequest &c) const;
	// The request this node lacks, every poll period: pulled of the coordinators it hears, else of the other nodes of its
	// shard (none: it has it, or it is over)
	std::vector<int> lacked_from(const KvCacheRequest &c) const;
	// A coordinator's poll from `src`, before this node's own in the order: this node's coordinator steps down for it
	bool steps_down_to(const KvCacheRequest &c, int src) const;

private:
	const NodeContext &node;
	const Link &link;
	const Assignment &assignment;
};

}	// namespace protocol
