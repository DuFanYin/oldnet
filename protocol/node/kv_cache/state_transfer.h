// KV cache transfer (StateTransfer, state_transfer.cpp): a whole state given from one node of a shard to another. A
// request's things, as all of them are (node_request.h): each reads only what its methods are given, and sends, logs
// and counts nothing.
#pragma once
#include <cstdint>
#include <map>
#include <set>

#include "protocol/msg.h"
#include "protocol/node/membership/node_facts.h"
#include "protocol/node/kv_cache/state_chain.h"
#include "protocol/settings.h"

struct ProtocolTest;

namespace protocol {

// State transfer (StateTransfer): a whole state given from one node of a shard to another, both sides of it, getting
// there's. At the giver: who asked for the whole state, and through which node; to whom it gave which copy. At the
// taker: when it last asked, how long it waits to ask again (twice as long each time, up to a poll period), and the
// nodes of its shard asked (one more each time: one copy comes, not one from each); and the one a node said is on its
// way. Which state the taker takes is the state chain's (takes_state, state_chain.h).
class StateTransfer {
public:
	// The giver: who asked for it, and through which node (-1: directly)
	const std::map<int, int> &asked_by() const { return asked_by_; }
	// to whom it gave its state, which copy (Z(q, step), ValueName::copy: on its way while given_coming says so)
	const std::map<int, ValueName> &given() const { return given_; }
	const ValueName *given_to(int x) const
	{
		auto g = given_.find(x);
		return g == given_.end() ? nullptr : &g->second;
	}
	// The taker: when it last asked, how long it waits to ask again, and the nodes of its shard asked
	uint64_t t_asked() const { return t_asked_; }
	uint64_t gap() const { return gap_; }
	const std::set<int> &tried() const { return tried_; }
	// a node said a state is on its way to this one: which node (-1: none), of which step, until when (it will have
	// left that node's link up, and quiet_ms after)
	int coming_from() const { return from; }
	int32_t coming_step() const { return step; }
	uint64_t coming_until() const { return until; }

	// The giver: x asked for it through `through`; x was given copy n; those who asked are given it now, or nobody is
	// (the snapshot came to nothing)
	void asked(int x, int through) { asked_by_[x] = through; }
	void gave(int x, const ValueName &n) { given_[x] = n; }
	void asks_end() { asked_by_.clear(); }
	// The taker: its state usable, it asks no more (the next ask starts over); it asks now (one more of its shard:
	// tries); node x said its state after step `step` is on its way, until then; no state is on its way to it, nor asked
	// for: the next ask starts over
	void asking_ends()
	{
		gap_ = 0;
		tried_.clear();
	}
	void asks(uint64_t now, const Settings &set);
	void tries(int x) { tried_.insert(x); }
	void on_its_way(int x, int32_t step, uint64_t until);
	void transfer_ends();
	// a new attempt: a state given in the attempt before is of no use (On its way), and one asked for starts over
	void attempt_begins()
	{
		given_.clear();
		transfer_ends();
	}

	// The taker, of request c: a whole state it would take is coming (a node there said it is on its way, or its pieces
	// come from a node there); it lags, which is a hint to ask for one (BulkPulling::ask_state)
	bool coming(const KvCacheRequest &c, const NodeFacts &node) const;
	static bool lags(const KvCacheRequest &c, const NodeFacts &node);

private:
	friend struct ::ProtocolTest;
	std::map<int, int> asked_by_;
	std::map<int, ValueName> given_;
	uint64_t t_asked_ = 0, gap_ = 0;
	std::set<int> tried_;
	int from = -1;
	int32_t step = NO_STATE;
	uint64_t until = 0;
};

}	// namespace protocol
