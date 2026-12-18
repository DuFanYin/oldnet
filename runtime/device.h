// A device on the host (docs/compute.md, Nodes as devices): what a process's endpoints (endpoint.h) share of the
// device it stands for. A node's process is one device, its node's endpoint and its coordinator endpoint on it; a
// requester's endpoint has one of its own that charges nothing.
// - Its link up, where the network gives it no rate of its own (link_free).
// - Its one core (device/core.h): the protocol's and the kernel's network work is charged to it as high work, a
//   message taken in (take), a datagram sent (sent), a tick (ticked); an event of the protocol begins once what was
//   charged before it is done (run), at the time it began on the core, so the loop's lateness does not add up.
// - The compute waits behind all of it: its padding (model/run/pad.h) reads shared.
// - Its storage (device/storage.h): the threads that read or write it (its checkpoints, its shard's load, the rows and
//   shards it gives, its compute's rows) wait their turns there, in shared.
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <utility>
#include <vector>

#include "device/clock.h"
#include "device/core.h"
#include "device/shared_device.h"
#include "device/spec.h"
#include "runtime/loop.h"

namespace runtime {

struct Endpoint;

struct HostDevice {
	HostDevice(Loop &loop, const device::CoreCosts &costs, const device::StorageSpec &storage = {});
	HostDevice(const HostDevice &) = delete;
	HostDevice &operator=(const HostDevice &) = delete;

	std::vector<Endpoint *> endpoints;	// its endpoints (each adds itself)
	uint64_t link_free = 0;		// pacing its link up: when all its endpoints sent so far will have left it

	device::SharedDevice shared;
	bool charged() const { return shared.costs.on(); }
	bool free() const;	// nothing waits for it, and the high work charged so far is done
	uint64_t free_at() const { return shared.free_at(); }
	void run(std::function<void()> f);	// an event of the protocol: now if the core is free, else in its turn
	// a message the protocol takes in, f, that reached the node at `at` (the kernel's stamp; 0: the time of the event
	// being run, or now when none is): in charged from then, or from when the core is free if later; f, an event at
	// that time
	template <class F> void take(uint64_t at, F &&f)
	{
		if (!charged()) {
			f();
			return;
		}
		const uint64_t t = at ? std::min(at, device::device_ns()) : time();
		const uint64_t end = shared.high(t, shared.costs.in);
		counts.core_in++;
		counts.core_in_ns += shared.costs.in;
		turn(end - shared.costs.in, f);
	}
	uint64_t sent();		// a datagram the event being run sends: out, after what is charged before it; when it has left the core
				// (nothing charged: now)
	void ticked(uint64_t tick_ns);	// a tick, the event being run: per_s times the node's life since the last, two ticks at most
	uint64_t time() const { return in_turn ? turn_at : device::device_ns(); }	// the core's time of the event being run; now if none is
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
