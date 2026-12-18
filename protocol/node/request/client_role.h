// The request's client's role, as this node takes it over and holds it (ClientRole, client_role.cpp; protocol/succession.h;
// docs/protocol.md, "The client's role"): whether it takes the role over now, what its device's client starts from, of
// whom it pulls the request it lacks (every node may become its client, so every node needs it), and whether its client
// yields to one before it in the order. A rule: it holds no state, reads a request's things and where the node is, and
// sends nothing; the core takes the role over, gives it up and pulls, in its order (Node).
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/io.h"
#include "protocol/link.h"
#include "protocol/node/assignment/membership.h"
#include "protocol/node/membership/node_facts.h"
#include "protocol/node/kv_cache/state_chain.h"

namespace protocol {

class ClientRole {
public:
	ClientRole(const NodeFacts &node, const Link &link, const Membership &membership) : node(node), link(link), membership(membership) {}

	// A request this node has whole (it can be its client), not over, whose client its device does not hold, of which
	// it has heard no client for its time (RequestClients::takes_over_at, woken then): due to be taken over, if this node
	// can be spared from its shard (Membership::spare, the core's)
	bool due(const KvCacheRequest &c) const;
	// what its device's client starts from: what this node has of the request (every node has it)
	ClientStart start(const KvCacheRequest &c) const;
	// The request this node lacks, every poll period: pulled of the clients it hears, else of the other nodes of its
	// shard (none: it has it, or it is over)
	std::vector<int> lacked_from(const KvCacheRequest &c) const;
	// A client's poll from `src`, before this node's own in the order: this node's client yields to it
	bool yields_to(const KvCacheRequest &c, int src) const;

private:
	const NodeFacts &node;
	const Link &link;
	const Membership &membership;
};

}	// namespace protocol
