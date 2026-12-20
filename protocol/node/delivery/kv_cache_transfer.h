// KV cache transfer (KvCacheTransfer, kv_cache_transfer.cpp): a KV cache given from one node of a shard to another. A
// request's things, as all of them are (request_delivery.h): each reads only what its methods are given, and sends, logs
// and counts nothing.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <set>

#include "protocol/msg.h"
#include "protocol/pieces.h"
#include "protocol/node/membership/node_context.h"
#include "protocol/node/request/kv_cache_chain.h"
#include "protocol/settings.h"

namespace protocol {

// KV cache transfer (KvCacheTransfer): a KV cache given from one node of a shard to another, both sides of it,
// delivery's. At the giver: who asked for the KV cache, and through which node; to whom it gave which copy; when each node
// last asked it for one, for the whole request (which pushing reads: a node that asks is catching up). At the
// taker: when it last asked, how long it waits to ask again (twice as long each time, up to a poll period), and the
// nodes of its shard asked (one more each time: one copy comes, not one from each); and the one a node said is in
// flight. Which KV cache the taker takes is the KV cache chain's (takes_kv_cache, kv_cache_chain.h).
class KvCacheTransfer {
public:
	// The giver: who asked for it, and through which node (-1: directly)
	const std::map<int, int> &asked_by() const { return asked_by_; }
	// to whom it gave its KV cache, which copy (Z(q, step): in flight while given_in_flight says so)
	const ValueName *given_to(int x) const
	{
		auto g = given.find(x);
		return g == given.end() ? nullptr : &g->second;
	}
	// when node x last asked this node for a KV cache (none: it has not), kept for the request: it is catching up until a
	// record of it taken later says otherwise (catching_up, pushing_nodes.h)
	std::optional<uint64_t> kv_cache_asked_at(int x) const
	{
		auto s = kv_cache_asked.find(x);
		return s == kv_cache_asked.end() ? std::nullopt : std::optional<uint64_t>(s->second);
	}
	// The taker: when it last asked, how long it waits to ask again, and the nodes of its shard asked
	uint64_t t_asked() const { return t_asked_; }
	uint64_t gap() const { return gap_; }
	const std::set<int> &tried() const { return tried_; }

	// The giver: x asked for it through `through`; x was given copy n; those who asked are given it now, or nobody is
	// (the snapshot came to nothing)
	void asked(int x, int through) { asked_by_[x] = through; }
	void kv_cache_asked_by(int x, uint64_t now) { kv_cache_asked[x] = now; }
	void gave(int x, const ValueName &n) { given[x] = n; }
	void giving_ends() { asked_by_.clear(); }
	// The taker: its KV cache able to progress, it asks no more (the next ask starts over); it asks now (one more of its shard:
	// tries); node x said its KV cache after step `step` is in flight, until then; no KV cache is in flight to it, nor asked
	// for: the next ask starts over
	void asking_ends()
	{
		gap_ = 0;
		tried_.clear();
	}
	void asks(uint64_t now, const Settings &set);
	void tries(int x) { tried_.insert(x); }
	void told_in_flight(int x, int32_t step, uint64_t until);
	void transfer_ends();
	// a new attempt: a KV cache given in the attempt before is of no use (In flight), and one asked for starts over
	void attempt_begins()
	{
		given.clear();
		transfer_ends();
	}

	// The taker, of request c: a KV cache it would take is coming (a node there said it is in flight, or its pieces
	// come from a node there, of what comes in pieces: Receiving::all_incoming). Whether to ask for one while its own
	// can progress is the scheduling's policy (Policies::catch_up_due)
	bool in_flight(const NodeRequest &c, const std::map<ValueName, IncomingValue> &incoming, const NodeContext &node) const;

private:
	std::map<int, int> asked_by_;
	std::map<int, ValueName> given;
	std::map<int, uint64_t> kv_cache_asked;
	uint64_t t_asked_ = 0, gap_ = 0;
	std::set<int> tried_;
	// a node said a KV cache is in flight to this one: which node (-1: none), of which step, until when (it will have
	// left that node's link up, and missing_timeout_ms after)
	int from = -1;
	int32_t step = no_step;
	uint64_t until = 0;
};

}	// namespace protocol
