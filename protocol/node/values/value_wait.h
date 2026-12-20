// What a request waits for at this node (docs/protocol.md, "Pulling a missing value"): the wait for what its next step
// needs (ValueWait), and whether a value of it is lost, which its KV cache cannot progress from (can_progress_from,
// node_request.h). What the nodes asked answered is the evidence's (ValueAnswers, value_answers.h); how the pulling of it
// goes, and what came of it in pieces, delivery's (AskedPeers, request_delivery.h; Receiving, receiving.h; PullTiming,
// pull_timing.h). A part of the request's core (NodeRequest), as the values it holds are: it reads only what its methods
// are given, and sends, logs and counts nothing.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include "protocol/msg.h"

namespace protocol {

// The wait (ValueWait): what the request waits for (of its next step, or the checkpoint it would take instead:
// Computing::wanted), since when, and whether a value of it is lost. What it learned pulling each value goes when what
// it waits for changes, told by the loop (Node::wait_changed): the answers (ValueAnswers::clear); the pieces pulled from one
// node at a time, the node asked for it, but when each kind of value last came (kept missing_timeout_ms) and the pulls
// of what still comes in pieces (Receiving::wait_changed); whom it asked and how far the asking went (AskedPeers).
class ValueWait {
public:
	// the values it waits for (none: it waits for nothing)
	const std::vector<ValueName> &values() const { return values_; }
	bool waits_for(const ValueName &n) const { return std::find(values_.begin(), values_.end(), n) != values_.end(); }
	uint64_t began() const { return began_; }
	// a value it waits for is lost
	bool lost() const { return lost_; }
	// when its KV cache last became one that cannot progress (0: never); only the simulation's oracle reads it
	uint64_t cannot_progress_since() const { return t_cannot_progress; }

	// It waits for w now, looked at whenever that may have changed: true when that is not what it waited for, the wait
	// begun anew (what it learned goes with it). A KV cache that cannot progress still cannot while what it waits for
	// of its step is the same: only the checkpoint it would take instead changed (The attempt's start)
	bool wait_for(std::vector<ValueName> w, uint64_t now);
	// it waits for nothing: the step it waited in is done, or its KV cache goes or is replaced (what it learned goes
	// with it)
	void wait_ends(uint64_t now);
	// a value it waits for of its step is lost, now: its KV cache cannot progress
	void lost_at(uint64_t now)
	{
		lost_ = true;
		t_cannot_progress = now;
	}

private:
	// what it waited for is no longer what it waits for
	void unblock(uint64_t now);

	std::vector<ValueName> values_;
	uint64_t began_ = 0;
	bool lost_ = false;
	uint64_t t_cannot_progress = 0;
};

}	// namespace protocol
