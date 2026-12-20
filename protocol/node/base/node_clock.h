// The node's clock (NodeClock): the time of the event being handled, which the node sets as each event comes; when it
// started, when it last ran and when it last found that it had not run for a while; and the decisions that wait for a
// time ("every wait is kept exactly", docs/protocol.md): each such time not yet come is noted as it is looked at
// (reached), and the node is woken at the earliest (wake_for_due), not only at its next tick.
#pragma once
#include <cstdint>
#include <optional>

#include "protocol/io.h"

namespace protocol {

class NodeClock {
public:
	uint64_t now() const { return now_; }
	const std::optional<uint64_t> &started() const { return started_; }
	// when it last found that it had not run for two poll periods (0: never): what it handles then may have waited for
	// it, of an age it cannot tell
	uint64_t paused() const { return paused_; }

	// an event comes at time t
	void event_at(uint64_t t) { now_ = t; }
	// it starts, at the time set (a restart: started anew)
	void start()
	{
		started_ = now_;
		last_ran = now_;
		paused_ = 0;
	}
	// it runs at time t (a message or a tick): paused when it had not for two poll periods (poll_ns each). A node that has
	// not run that long (stopped, or its machine busy elsewhere) handles then what waited for it, as if it had just come;
	// for failure_timeout_ms it tells no coordinator that it heard from a node (NeighbourReport): how long ago it did, it
	// cannot tell
	void ran(uint64_t t, uint64_t poll_ns)
	{
		if (last_ran && t - last_ran > 2 * poll_ns)
			paused_ = t;
		last_ran = t;
	}

	// time t has come; if not, it is noted: the node is woken at the earliest time noted (wake_for_due)
	bool reached(uint64_t t) const
	{
		if (now_ >= t)
			return true;
		if (!due || t < due)
			due = t;
		return false;
	}
	// a tick: the times noted before it are looked at again in it
	void tick_begins() { due = 0; }
	// woken at the earliest time a decision waits for (NodeNetwork::wake_at), unless it is to be woken before
	void wake_for_due(NodeNetwork &net)
	{
		if (due && (wake_due <= now_ || due < wake_due)) {
			wake_due = due;
			net.wake_at(due);
		}
	}
	// woken at time t: for the time it asked to be woken at; and so, then asked no longer
	bool wakes_for_due(uint64_t t) const { return wake_due && t >= wake_due; }
	bool woken_for_due(uint64_t t)
	{
		if (!wakes_for_due(t))
			return false;
		wake_due = 0;
		return true;
	}

private:
	uint64_t now_ = 0;
	std::optional<uint64_t> started_;	// none: not yet
	uint64_t last_ran = 0, paused_ = 0;
	mutable uint64_t due = 0;	// the earliest time noted since it last ticked (0: none)
	uint64_t wake_due = 0;		// the time it asked to be woken for one (0: none)
};

}	// namespace protocol
