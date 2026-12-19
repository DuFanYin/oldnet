// Pushing (pushing.cpp): what this node makes, sent at once to the nodes that will need it (whom: by the tensor-parallel
// groups, pushing_nodes.h; to a node that showed a push did not arrive, for a while: pushing to the late,
// LateReceivers), in pieces with their parity, each piece to every taker before the next (send_in_turn); where each
// value went (ValueStore::push_went, push_leaves). It holds each request's late receivers itself, and the loop tells it
// of the request's end. A rule: it holds no KV cache, reads a request's things, writes where its values went, and
// sends. The loop hands it the values this node made.
//
// Pushing is an optimization: the integrated model has none, and with it off every value is pulled. The protocol's core
// knows it only as Pushes (delivery/pushes.h), which it implements with its conclusions: what should have come unasked
// and is missed, the parity that makes it up still to come, whose link up is busy with it, whether a sum comes here
// whole in place of its partial sums, the evidence that a push misses a node. The core includes nothing of this
// folder, nor reads its settings (tests/layers.py).
#pragma once
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/node/delivery/pushes.h"
#include "protocol/node/delivery/transport.h"
#include "protocol/node/pushing/late_receivers.h"
#include "protocol/node/pushing/pushing_nodes.h"

namespace protocol {

class Pushing final : public Pushes {
public:
	Pushing(const NodeContext &node, const Link &link, NodeCounts &counts, Transport &transport)
		: node(node), link(link), counts(counts), transport(transport)
	{
	}

	// As the core sees it (pushes.h), by who pushes what to whom (pushing_nodes.h): what should have come unasked and is
	// missed, by what came after it from those that send it (missed), and the parity that makes it up still to come
	// (repair_coming); whose link up is busy pushing; whether a sum comes here whole (a hot standby); pulled weighs the
	// evidence for pushing to the late
	int missed(const NodeRequest &c, const ValueName &t) const override;
	bool repair_coming(const NodeRequest &c, const ValueName &t, const IncomingValue &k) const override;
	bool busy(const NodeRequest &c, int x) const override;
	bool sum_comes(const NodeRequest &c, const ValueName &s) const override;
	void pulled(const NodeRequest &c, int src, const ValueName &n, int32_t waited_ms) override;

	// A request's life, as the loop tells it: over (pushing to the late ends); gone from this node
	void request_over(const NodeRequest &c);
	void request_gone(uint32_t request_id) { late.erase(request_id); }

	// whom this node pushes a value it made to, of its takers: those the groups say (`grouped`, the first of `to`),
	// then those shown late (targets)
	struct Targets {
		std::vector<int> to;
		size_t grouped = 0;
	};
	Targets targets(const NodeRequest &c, const std::vector<int> &takers, std::vector<int> grouped);

	// what it made, pushed: a value; its partial sum of all-reduce `allreduce` of step `step` made in slices
	// (Computing::partial_out), each but its own rank's to the shard of its rank; a token (the nodes it went to)
	void push(NodeRequest &c, const ValueName &n, const Value &v);
	void push_slices(NodeRequest &c, uint32_t allreduce, int32_t step);
	std::vector<int> push_token(NodeRequest &c, int32_t step);

	// what it says of itself for pushing in its record, measured when it tells its neighbours (said_for_pushing)
	int32_t to_say(const NodeRequest &c) const;

private:
	TensorParallelGroups groups(const NodeRequest &c) const { return TensorParallelGroups(c, node, (size_t)link.datagram_max); }
	void count_push(bool late_alone, size_t bytes);
	// values sent each to its node, the first piece of each before the second of any, each in pieces with its parity
	// after all else, a value of one datagram sent again (again: its copies this node sends besides the first) after
	// the parities (send_in_turn)
	struct InTurn {
		int to;
		const MsgHeader *h;
		const std::vector<char> *data;	// alive while it is sent
		int again = 0;
	};
	void send_in_turn(const std::vector<InTurn> &to);

	const NodeContext &node;
	const Link &link;
	NodeCounts &counts;
	Transport &transport;
	std::map<uint32_t, LateReceivers> late;	// of each request: to whom it pushes late
};

}	// namespace protocol
