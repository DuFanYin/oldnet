// Who pushes what a shard makes, to whom, of a request on this node (docs/protocol.md, "Pushing"; why each is so:
// pushing_nodes.cpp): by the layout, and by the evidence this node has of the nodes (alive, catching up, able to
// progress) and of its own KV cache. Each stage's
// nodes form tensor-parallel groups, one node of each rank, that do the stage's all-reduces among themselves; the
// nodes left over are hot standbys, which compute as the others do and are handed each sum whole. The pushing nodes
// push by it (Pushing) and the takers wait by it for a push, so it is one rule for both. Of getting a value there, not
// of whether it is right: a push is a hint, and what is not pushed is pulled. The core knows it only through Pushing's
// answers as Pushes (delivery/pushes.h): with pushing off nobody pushes, and the core pulls once a value is waited for
// long enough.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/layout.h"
#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/node/membership/node_context.h"
#include "protocol/node/delivery/request_delivery.h"
#include "protocol/settings.h"

namespace protocol {

// Where a value made on shard `here` goes: to the nodes of a shard, or to each of some stages. A partial sum or a
// slice of the sum, to the stage; the sum whole, to the shard (its hot standbys); the head's partial sum of a stage
// before the last, to its stage's partner (Layout::head_from); what the stage hands on, to the nodes of this rank in
// the next stage; the last stage's input to the head, to each stage this shard is the partner of.
struct Route {
	bool to_shard = false;
	std::vector<int32_t> to;	// the shard, or the stages
};
Route route(const ValueName &n, const Layout &layout, int32_t here);


// Node x is catching up (as this node knows: of itself at once, of another by its record and its asking for a KV cache).
bool catching_up(const RequestDelivery &d, int x, const NodeContext &node);

// What a request's groups were worked out of, and what was worked out: kept between questions (Pushing) while all of it
// is as it was: the directory, the nodes alive (Contacts::version), what the records say of each node's standing
// (PeerRecords::standing_changes), the nodes that asked for a KV cache, the attempt, and this node's place and state
struct GroupsMemo {
	struct Order {
		std::vector<int> nodes;	// the candidates, then the rest; each by its place in the layout
		int candidates = 0;
	};
	struct Key {
		uint64_t directory = 0, standing = 0, alive = 0, asked = 0, attempt = 0;
		int32_t shard = -1;
		bool ready = false, can_progress = false, catching = false, valid = false;
		bool operator==(const Key &) const = default;
	} key;
	std::map<int32_t, Order> orders;
	std::map<int32_t, int> completes;
};

// The tensor-parallel groups of a request, as this node knows them now (pushing_nodes.cpp tells how they are formed),
// and who pushes what to whom by them. Made for one question or one push: it keeps the orders it works out meanwhile,
// in memo while what they are made of is as it was (none: for this question only).
class TensorParallelGroups {
public:
	TensorParallelGroups(const RequestDelivery &d, const NodeContext &node, const Link &link, GroupsMemo *memo = nullptr);
	TensorParallelGroups(const TensorParallelGroups &) = delete;

	// the nodes that push value n to node y, first the one whose copy is the first, a node once for each copy it sends
	// (none: nobody pushes it to y)
	std::vector<int> sources(const ValueName &n, int y);
	// the copies of value n node x pushes to node y (0: none)
	int sends(int x, const ValueName &n, int y);
	bool pushes(int x, const ValueName &n, int y);
	// node x pushes its shard's values: one of its shard's nodes in a complete group (of any candidate, its stage
	// having none)
	bool busy(int x);
	// value n goes in one datagram, by what this node has of it, or of its all-reduce being computed (false: in pieces,
	// or not known)
	bool one_datagram(const ValueName &n) const;
	// of shard q, the nodes that push what it gives other shards: its nodes in complete groups (of its candidates, its
	// stage having none; all its nodes, it having no candidate), in order (none: q is no shard)
	std::vector<int> pool(int32_t q);

private:
	using Order = GroupsMemo::Order;
	const Order &order(int32_t q);
	int complete(int32_t g);	// the stage's complete groups: its ranks' fewest candidates
	int32_t shard_of(int x) const;
	std::vector<int> ready_nodes(int32_t q) const;	// shard q's nodes ready there, by their place in the layout
	bool candidate(int y) const;

	const RequestDelivery &d;
	const NodeRequest &c;
	const NodeContext &node;
	size_t piece_max;	// a value of one datagram at most (Link::piece_max)
	GroupsMemo own;		// for this question only, or kept
	GroupsMemo &memo;
};

}	// namespace protocol
