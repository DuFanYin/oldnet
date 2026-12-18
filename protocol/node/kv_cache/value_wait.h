// What a request waits for at this node (docs/protocol.md, "Pulling a missing value"): the wait for what its next step
// needs (ValueWait), and whether a value of it is at a dead end, which its state cannot go on from (ShardState::usable).
// What it learned of each value, and what came of it in pieces, is the value's (ValueStore, value_store.h); how the
// pulling of it goes, getting there's (AskedPeers, asked_peers.h; PullTiming, pull_timing.h).
// A request's things, as all of them are (node_request.h): each reads only what its methods are given, and sends, logs and
// counts nothing.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include "protocol/node/values/value_store.h"
#include "protocol/settings.h"

struct ProtocolTest;

namespace protocol {

// The wait (ValueWait): what the request waits for (of its next step, or the checkpoint it would take instead:
// Computing::wanted), since when, and whether a value of it is at a dead end. What it learned of each value pulling it
// (the answers, the pieces pulled from one node at a time, the node asked for it, when it last came) is the value's
// (ValueStore), and goes when what it waits for changes but for when each kind of value last came (kept quiet_ms) and
// the pulls of what still comes in pieces (ValueStore::wait_changed); whom it asked and how far the asking went is
// AskedPeers', which goes with it.
class ValueWait {
public:
	// the values it waits for (none: it waits for nothing)
	const std::vector<ValueName> &values() const { return block; }
	bool waits_for(const ValueName &n) const { return std::find(block.begin(), block.end(), n) != block.end(); }
	uint64_t began() const { return t_block; }
	// a value it waits for is at a dead end
	bool stuck() const { return stuck_; }
	// when its state last became one that cannot go on (0: never); only the simulation's judge reads it
	uint64_t unusable_since() const { return t_unusable; }

	// It waits for w now, looked at whenever that may have changed: true when that is not what it waited for, the wait
	// begun anew (AskedPeers::wait_changed goes with it). A state that cannot go on still cannot while what it waits for
	// of its step is the same: only the checkpoint it would take instead changed (Get)
	bool wait_for(std::vector<ValueName> w, uint64_t now, const Settings &set, ValueStore &values);
	// it waits for nothing: the step it waited in is done, or its state goes or is replaced (AskedPeers::wait_changed
	// goes with it)
	void wait_ends(uint64_t now, const Settings &set, ValueStore &values);
	// a value it waits for of its step is at a dead end, now: its state cannot go on
	void stuck_at(uint64_t now)
	{
		stuck_ = true;
		t_unusable = now;
	}

private:
	friend struct ::ProtocolTest;
	// what it waited for is no longer what it waits for
	void unblock(uint64_t now, const Settings &set, ValueStore &values);

	std::vector<ValueName> block;
	uint64_t t_block = 0;
	bool stuck_ = false;
	uint64_t t_unusable = 0;
};

}	// namespace protocol
