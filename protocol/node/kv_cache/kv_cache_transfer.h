// KV cache transfer (KvCacheTransfer, kv_cache_transfer.cpp): a KV cache given from one node of a shard to another. A
// request's things, as all of them are (node_request.h): each reads only what its methods are given, and sends, logs
// and counts nothing.
#pragma once
#include <cstdint>
#include <map>
#include <set>

#include "protocol/msg.h"
#include "protocol/node/membership/node_context.h"
#include "protocol/node/kv_cache/kv_cache_chain.h"
#include "protocol/settings.h"

namespace protocol {

// KV cache transfer (KvCacheTransfer): a KV cache given from one node of a shard to another, both sides of it, getting
// there's. At the giver: who asked for the KV cache, and through which node; to whom it gave which copy. At the
// taker: when it last asked, how long it waits to ask again (twice as long each time, up to a poll period), and the
// nodes of its shard asked (one more each time: one copy comes, not one from each); and the one a node said is in
// flight. Which KV cache the taker takes is the KV cache chain's (takes_kv_cache, kv_cache_chain.h).
class KvCacheTransfer {
public:
	// The giver: who asked for it, and through which node (-1: directly)
	const std::map<int, int> &asked_by() const { return asked_by_; }
	// to whom it gave its KV cache, which copy (Z(q, step), ValueName::copy: in flight while given_in_flight says so)
	const ValueName *given_to(int x) const
	{
		auto g = given_.find(x);
		return g == given_.end() ? nullptr : &g->second;
	}
	// The taker: when it last asked, how long it waits to ask again, and the nodes of its shard asked
	uint64_t t_asked() const { return t_asked_; }
	uint64_t gap() const { return gap_; }
	const std::set<int> &tried() const { return tried_; }

	// The giver: x asked for it through `through`; x was given copy n; those who asked are given it now, or nobody is
	// (the snapshot came to nothing)
	void asked(int x, int through) { asked_by_[x] = through; }
	void gave(int x, const ValueName &n) { given_[x] = n; }
	void asks_end() { asked_by_.clear(); }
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
	void in_flight(int x, int32_t step, uint64_t until);
	void transfer_ends();
	// a new attempt: a KV cache given in the attempt before is of no use (In flight), and one asked for starts over
	void attempt_begins()
	{
		given_.clear();
		transfer_ends();
	}

	// The taker, of request c: a KV cache it would take is coming (a node there said it is in flight, or its pieces
	// come from a node there); it lags, which is a hint to ask for one (BulkPulling::ask_kv_cache)
	bool in_flight(const KvCacheRequest &c, const NodeContext &node) const;
	static bool lags(const KvCacheRequest &c, const NodeContext &node);

private:
	std::map<int, int> asked_by_;
	std::map<int, ValueName> given_;
	uint64_t t_asked_ = 0, gap_ = 0;
	std::set<int> tried_;
	// a node said a KV cache is in flight to this one: which node (-1: none), of which step, until when (it will have
	// left that node's link up, and missing_timeout_ms after)
	int from = -1;
	int32_t step = no_step;
	uint64_t until = 0;
};

}	// namespace protocol
