// Who holds a request's coordinator (docs/protocol.md, "The coordinator's role"). The coordinator is a role a node takes on: the node
// leaves its shard and its device holds the coordinator (endpoint Layout::coordinator_of), whose KV cache is only what it rebuilds
// from the nodes (the request and its tokens, the attempt, the completed checkpoint: every node holds them). The nodes are
// in one order for each request, fixed by its number (succession_before). A node that can be spared from its shard
// (Assignment::spare: another node of it stays, by the guard's rule, leave_guard) and hears of no coordinator takes the role
// over once it has waited its place among such nodes times a poll round since it could (RequestCoordinators::takes_over), so
// that by then the first poll of one before it has reached it; a coordinator that hears of one before it in the order steps down
// (Node::poll_msg). A wrong judgement makes two coordinators for a while, which is
// safe: a node leaves its shard only for one farther on than itself, and a coordinator follows the greatest attempt it sees.
// Shared by the node, which takes the role over and steps down, and the coordinator, which tells each node its place.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/layout.h"
#include "protocol/link.h"
#include "protocol/settings.h"

namespace protocol {

// node a comes before node b in request req's order: by a number fixed by the two (order_start), then by number
bool succession_before(uint32_t req, int a, int b);

// Each node's place in request req's order among the nodes that can be spared (spare, by node), -1 for one that
// cannot: what the coordinator tells each node in its polls
std::vector<int32_t> succession_places(uint32_t req, const std::vector<char> &spare);

// Node n's place before any coordinator told it one: as the layout gives it, with every node on its home shard and none
// holding a KV cache, when the nodes that can be spared are all but the lowest-numbered of each shard (the guard's rule
// with no KV cache: leave_guard), the nodes from S on. At a request's start that is what its coordinator would tell.
int32_t layout_place(const Layout &layout, uint32_t req, int n);

// The node that takes request req's coordinator role first as the layout gives it (layout_place 0: the first of the nodes
// from S on in the order); -1: none (N = S)
int layout_first_coordinator(const Layout &layout, uint32_t req);

// A poll round: how long a node waits for each node before it that could take the role over, so that one has taken it
// and its first poll has reached this node. The node before acts on its tick (up to tick_ms after its time), and its
// first poll goes to the N nodes one after the other through the device's core and on its link up (one token in it,
// as most carry), then a link's delay on; the times the two count from (each one's last hearing of a coordinator) are as far
// apart as a poll's N sends.
uint64_t poll_round_ns(const Layout &layout, const Link &link, const Settings &set);

}	// namespace protocol
