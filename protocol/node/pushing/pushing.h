// Pushing (pushing.cpp): what this node makes, sent at once to the nodes that will need it (whom: by the tensor-parallel
// groups, pushing_nodes.h; to a node that showed a push did not arrive, for a while: pushing to the late,
// LateReceivers), in pieces with their parity, each piece to every taker before the next (send_in_turn); where each
// value went (Sent::push_went, push_leaves). It holds each request's late receivers itself, and the loop tells it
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
#include <set>
#include <vector>

#include "protocol/node/delivery/pushes.h"
#include "protocol/node/delivery/transport.h"
#include "protocol/node/pushing/pushing_nodes.h"

namespace protocol {

// Pushing to the late (LateReceivers): the nodes and coordinators that waited for a value this node made long ago and had
// none of it (the pushes do not reach them), and until when this node pushes to them too (Pushing::pulled weighs the
// evidence).
class LateReceivers {
public:
	// of the takers, those it pushes to as late now
	std::vector<int> pushed_to(const std::vector<int> &takers, uint64_t now) const;

	// x is shown late now: pushed to until `until`; true when it was not pushed to as late now
	bool late(int x, uint64_t now, uint64_t until);
	// the request is over: pushing to the late ends
	void clear() { push_to.clear(); }

private:
	std::map<int, uint64_t> push_to;	// by node or coordinator, until when
};

class Pushing final : public Pushes {
public:
	Pushing(const NodeContext &node, const Link &link, NodeCounts &counts, Transport &transport,
		const std::map<uint32_t, RequestDelivery> &requests)
		: node(node), link(link), counts(counts), transport(transport), requests(requests)
	{
	}

	// As the core sees it (pushes.h), by who pushes what to whom (pushing_nodes.h): what should have come unasked and is
	// missed, by what came after it from those that send it (missed), and the parity that makes it up still to come
	// (repair_coming); whose link up is busy pushing; whether a sum comes here whole (a hot standby); pulled weighs the
	// evidence for pushing to the late
	int missed(uint32_t request_id, const ValueName &t) const override;
	std::vector<int> pushed_by(uint32_t request_id, const ValueName &t) const override;
	bool repair_coming(uint32_t request_id, const ValueName &t, const IncomingValue &k) const override;
	bool busy(uint32_t request_id, int x) const override;
	bool sum_comes(uint32_t request_id, const ValueName &s) const override;
	void pulled(uint32_t request_id, int src, const ValueName &n, int32_t waited_ms) override;
	int32_t for_pushing(uint32_t request_id) const override { return records_for_pushing(request_id).own; }

	// What the nodes said for pushing in their records of request request_id (pushing_nodes.h), as the loop tells it:
	// this node tells its record of d now (what it says measured: for_pushing_now); the KV cache of request_id went or
	// was replaced (nothing said of it until it tells again); node x's record of request_id taken
	const RecordsForPushing &records_for_pushing(uint32_t request_id) const;
	void tells(const RequestDelivery &d);
	void kv_cache_changed(uint32_t request_id)
	{
		RecordsForPushing &r = records_for_pushing_[request_id];
		r.own = 0;
		r.changes++;
	}
	void record_in(uint32_t request_id, int x, int32_t for_pushing)
	{
		RecordsForPushing &r = records_for_pushing_[request_id];
		r.others[x] = for_pushing;
		r.changes++;
	}

	// A request's life, as the loop tells it: over (pushing to the late ends); gone from this node
	void request_over(uint32_t request_id);
	void request_gone(uint32_t request_id)
	{
		late.erase(request_id);
		records_for_pushing_.erase(request_id);
		groups_memo.erase(request_id);
	}
	// the requests it keeps something of (to whom it pushes late, what was said for pushing), each one the node's
	// (NodeChecks)
	std::set<uint32_t> requests_kept() const
	{
		std::set<uint32_t> out;
		for (const auto &[k, l] : late)
			out.insert(k);
		for (const auto &[k, s] : records_for_pushing_)
			out.insert(k);
		return out;
	}


	// what it made, pushed: a value; its partial sum of all-reduce `allreduce` of step `step` made in slices
	// (Computing::make_part), each but its own rank's to the shard of its rank; a token (the nodes it went to)
	void push(RequestDelivery &d, const ValueName &n, const Value &v);
	void push_slices(RequestDelivery &d, uint32_t allreduce, int32_t step);
	std::vector<int> push_token(RequestDelivery &d, int32_t step);

private:
	// whom this node pushes a value it made to, of its takers: those the groups say (`grouped`, the first of `to`),
	// then those shown late to request request_id (targets)
	struct Targets {
		std::vector<int> to;
		size_t grouped = 0;
	};
	Targets targets(uint32_t request_id, const std::vector<int> &takers, std::vector<int> grouped);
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
	const std::map<uint32_t, RequestDelivery> &requests;	// the node's: a question is of one of them, by its id
	std::map<uint32_t, LateReceivers> late;	// of each request: to whom it pushes late
	std::map<uint32_t, RecordsForPushing> records_for_pushing_;	// ... what the nodes said for pushing
	mutable std::map<uint32_t, GroupsMemo> groups_memo;	// ... its groups, as worked out last (TensorParallelGroups)
};

}	// namespace protocol
