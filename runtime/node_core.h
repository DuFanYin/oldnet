// A node's one core (device/core.h; docs/compute.md, Nodes as devices) as its loop's thread uses it: the protocol's and
// the kernel's network work charged to it as high work, and the protocol's events each in its turn of it.
// - What is charged: a message the protocol takes in, in (Endpoint: the next stays in its socket until the core is free,
//   as on the device its kernel queues it); a datagram it sends, out (Endpoint::out: it leaves once that is done; a
//   message over a connection is charged as one); a tick, per_s times the node's life since the last tick.
// - The gate (run): an event of the protocol (a tick, a wake, the compute's and the storage's answers, a message to
//   itself) begins once the high work charged before it is done, in the order the events came.
// - The core's own time: an event is at the time it began on the core (take: a datagram when it reached the node, by
//   the kernel's stamp, or when the core was free, if later; run: another event when it came, or when the core was
//   free), not at the host's time the loop got to it, which is later by however late the loop woke. What the event
//   charges goes on from that time (sent, ticked). So the loop's lateness does not add up from one event to the next;
//   a datagram that leaves later than the core sent it is counted late (Endpoint::out).
// - The compute waits behind all of it: its padding (device/pad.h, CpuPad::core) reads shared.
// A client has none: nothing is charged, nothing waits.
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <utility>

#include "device/core.h"
#include "runtime/loop.h"

namespace runtime {

struct NodeCore {
	NodeCore(Loop &loop, const base::CoreCosts &costs);
	NodeCore(const NodeCore &) = delete;
	NodeCore &operator=(const NodeCore &) = delete;

	base::SharedCore shared;
	bool free() const;	// nothing waits for it, and the high work charged so far is done
	uint64_t free_at() const { return shared.free_at(); }
	void run(std::function<void()> f);	// an event of the protocol: now if the core is free, else in its turn
	// a message the protocol takes in, f, that reached the node at `at` (the kernel's stamp; 0: the time of the event
	// being run, or now when none is): in charged from then, or from when the core is free if later; f, an event at
	// that time
	template <class F> void take(uint64_t at, F &&f)
	{
		const uint64_t t = at ? std::min(at, now_ns()) : time();
		const uint64_t end = shared.high(t, shared.costs.in);
		counts.core_in++;
		counts.core_in_ns += shared.costs.in;
		turn(end - shared.costs.in, f);
	}
	uint64_t sent();		// a datagram the event being run sends: out, after what is charged before it; when it has left the core
	void ticked(uint64_t tick_ns);	// a tick, the event being run: per_s times the node's life since the last, two ticks at most
	uint64_t time() const { return in_turn ? turn_at : now_ns(); }	// the core's time of the event being run; now if none is
	// a datagram the core sent at `at` leaves now, later (Endpoint::out): the loop was behind the core from `at` to now.
	// Late, by how much; and the time the loop was behind, the union of those spans: the datagrams of a burst left
	// late together count their span once (their ends come in order, now never goes back)
	void left_late(uint64_t at, uint64_t now)
	{
		counts.core_late++;
		counts.core_late_ns += now - at;
		if (now > behind_until) {
			counts.core_behind_ns += now - std::max(at, behind_until);
			behind_until = now;
		}
	}

	// ns charged and what for: messages in, datagrams out, ticks; the events that waited for the core and the longest
	// wait; datagrams held until the core had sent them (Endpoint::out); datagrams that left later than the core had sent
	// them (the loop behind the core), by how much in all, and the time it was behind (left_late); the most bytes held
	// at once
#define NODE_CORE_COUNTS(X) \
	X(core_in) X(core_in_ns) X(core_out) X(core_out_ns) X(core_tick_ns) X(core_waited) X(core_wait_most_ns) X(core_held) \
	X(core_late) X(core_late_ns) X(core_behind_ns) X(core_held_most_bytes)
	struct Counts {
#define X(n) uint64_t n = 0;
		NODE_CORE_COUNTS(X)
#undef X
		template <class F> void each(F &&f) const
		{
#define X(n) f(#n, n);
			NODE_CORE_COUNTS(X)
#undef X
		}
	} counts;

private:
	Loop &loop;
	std::deque<std::pair<uint64_t, std::function<void()>>> waiting;	// since when, the event
	bool turn_set = false;			// a turn of the waiting scheduled (drain)
	uint64_t last_tick;
	bool in_turn = false;			// an event is being run, at turn_at on the core
	uint64_t turn_at = 0;
	uint64_t behind_until = 0;		// the loop's time behind the core is counted up to here (left_late)
	void drain();
	template <class F> void turn(uint64_t t, F &&f)
	{
		const bool was = in_turn;
		const uint64_t was_at = turn_at;
		in_turn = true;
		turn_at = t;
		f();
		in_turn = was;
		turn_at = was_at;
	}
};

}	// namespace runtime
