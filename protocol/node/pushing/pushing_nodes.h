// Who pushes what a shard makes, to whom, of a request on this node: the tensor-parallel groups, worked out of the
// layout and of this node's evidence (docs/protocol.md, "Pushing"). The pushers push by it and the takers wait by it,
// one rule for both; a push is a hint, and what is not pushed is pulled.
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

// Where a value made on shard `here` goes: the nodes of a shard (a sum whole: its hot standbys), or of each of some
// stages (a partial sum or a slice: the stage; what a stage hands on: the next; the head's values: the partners)
struct Route {
	bool to_shard = false;
	std::vector<int32_t> to;	// the shard, or the stages
};
Route route(const ValueName &n, const Layout &layout, int32_t here);


// Node x is catching up (it took the KV cache of a node farther on, and has not begun a step since whose input it did
// not pull whole), as this node knows: of itself at once, of another by its record or its asking this node for a KV cache
bool catching_up(const RequestDelivery &d, int x, const NodeContext &node);

// A request's groups as worked out, kept between questions while what they were worked out of (key) is unchanged
struct GroupsMemo {
	struct Order {
		std::vector<int> nodes;	// the candidates (those catching up last), then the rest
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

// A request's tensor-parallel groups as this node knows them now, and who pushes what to whom by them: made for one
// question or push, its orders kept in memo (none: for this question only)
class TensorParallelGroups {
public:
	TensorParallelGroups(const RequestDelivery &d, const NodeContext &node, const Link &link, GroupsMemo *memo = nullptr);
	TensorParallelGroups(const TensorParallelGroups &) = delete;

	// the nodes that push value n to node y, the first copy's first, a node once for each copy it sends
	std::vector<int> sources(const ValueName &n, int y);
	// the copies of value n node x pushes to node y (0: none)
	int sends(int x, const ValueName &n, int y);
	bool pushes(int x, const ValueName &n, int y);
	// node x pushes its shard's values: it is in a complete group (or, its stage having none, a candidate)
	bool busy(int x);
	// value n goes in one datagram, by what this node has of it or of its all-reduce (false: in pieces, or not known)
	bool one_datagram(const ValueName &n) const;
	// shard q's nodes that push what it gives other shards, in order: those in complete groups, else its candidates, else
	// all of them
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
