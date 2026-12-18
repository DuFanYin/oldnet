// The node as a request's things read it (NodeContext): its number, the shard it is on and whether it is ready there
// (Assignment's), the run's layout and settings, its clock (now, and the times a decision waits for: NodeClock::reached),
// and what it has of the others: their records (Directory) and when each was last heard from (Contacts). Made once, by
// the node's Assignment; each field follows the node (a reference), so nothing is made again for a call. The rules read
// the node through it too, and the one order in which this node asks nodes for a thing is of these facts (ask_order).
#pragma once
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "protocol/layout.h"
#include "protocol/node/membership/contacts.h"
#include "protocol/node/membership/directory.h"
#include "protocol/node/base/node_clock.h"
#include "protocol/order.h"
#include "protocol/settings.h"
#include "protocol/value_roles.h"

namespace protocol {

struct NodeContext {
	const Layout &layout;
	const Settings &set;
	const int id;
	const int &shard;	// -1: none
	const bool &ready;
	const NodeClock &clock;
	const Directory &directory;
	const Contacts &contacts;

	uint64_t now() const { return clock.now(); }
	// what a value's name says, seen from its shard (value_roles.h)
	ValueRoles roles() const { return ValueRoles(layout, shard); }
	// The one order in which nodes are asked for a thing, one at a time (protocol/order.h): those heard directly
	// lately first, then those that have it by evidence (has: 2, it said so or sent pieces of it; 1, by its record or
	// its shard), then those near (in this node's rack), then those not busy (a node that pushes what its
	// shard makes: its link up carries that), then from where this node starts for the thing (thing: name_key of the
	// value or the checkpoint)
	std::vector<int> ask_order(std::vector<int> v, uint64_t key, const std::function<int(int)> &has,
				   const std::function<bool(int)> &busy) const
	{
		return protocol::ask_order(std::move(v), layout.N, order_start(id, key),
					   [this](int x) { return layout.is_node(x) && contacts.of(x).both_ways(set, clock.now()); }, has,
					   [&](int x) { return layout.same_rack(id, x); }, busy);
	}
};

}	// namespace protocol
