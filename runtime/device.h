// A device on the host: what a process's endpoints (endpoint.h) share of the
// device it stands for. A node's process is one device, its node's endpoint on it; a requester's endpoint has one of
// its own that charges nothing.
// - Its one core (device/core.h): the kernel's network work is charged to it as high work, a datagram taken in (take)
//   and one sent (sent), and so is the protocol's own, by the instructions the loop's thread retires in each event of
//   the protocol (a turn of the core: what it did before each datagram it sends, then the rest at its end); an event
//   begins once what was charged before it is done (run), at the time it began on the core, so the loop's lateness
//   does not add up.
// - The compute waits behind all of it: its padding (model/run/pad.h) reads shared.
// - Its storage (device/storage.h): the threads that read or write it (its logs, its shard's load, the rows and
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

struct HostDevice {
	HostDevice(Loop &loop, const device::CoreCosts &costs, const device::StorageSpec &storage = {});
	HostDevice(const HostDevice &) = delete;
	HostDevice &operator=(const HostDevice &) = delete;

	device::SharedDevice shared;
	bool charged() const { return shared.costs.on(); }
	// the protocol's work charged by its instructions: this thread's counters opened with the device (not in its
	// first event), read only then
	bool counts_work() const { return shared.costs.instruction_ps > 0; }
	bool free() const;  // nothing waits for it, and the high work charged so far is done
	uint64_t free_at() const { return shared.free_at(); }
	void
	run(std::move_only_function<void()> f);  // an event of the protocol: now if the core is free, else in its turn
	// an event from another thread (the compute's, the storage's) or for the loop's next pass (one endpoint of the
	// device to another): run in the loop's thread, in its turn of the core. What it uses lives until the loop
	// stops: the process holds it longer than the loop runs (runtime/node/node.cpp)
	void post(std::move_only_function<void()> f)
	{
		loop.post([this, f = std::move(f)]() mutable { run(std::move(f)); });
	}
	// a message the protocol takes in, f, that reached the node at `at` (the kernel's stamp; 0: the time of the
	// event being run, or now when none is): in charged from then, or from when the core is free if later; f, an
	// event at that time
	template <class F> void take(uint64_t at, F &&f)
	{
		if (!charged()) {
			f();
			if (!in_turn && after_event)
				after_event();
			return;
		}
		const uint64_t t = at ? std::min(at, device::device_ns()) : time();
		const uint64_t end = shared.high(t, shared.costs.in);
		counts.core_in++;
		counts.core_in_ns += shared.costs.in;
		turn(end - shared.costs.in, f);
	}
	uint64_t sent();  // a datagram the event being run sends: the event's work so far, then out, after what is
			  // charged before them; when it has left the core (nothing charged: now)
	uint64_t time() const
	{
		return in_turn ? turn_at : device::device_ns();
	}  // the core's time of the event being run; now if none is
	// after each event of the protocol, once it is done (not one within another), outside what the core is charged:
	// what the process does on what the protocol then says (a call it asks for at a time, runtime/node/node.cpp)
	std::function<void()> after_event;
	// a datagram the core sent at `at` leaves now, later (Endpoint::out): the loop was behind the core from `at` to
	// now. Late, by how much; and the time the loop was behind, the union of those spans: the datagrams of a burst
	// left late together count their span once (their ends come in order, now never goes back)
	void left_late(uint64_t at, uint64_t now)
	{
		counts.core_late++;
		counts.core_late_ns += now - at;
		if (now > behind_until) {
			counts.core_behind_ns += now - std::max(at, behind_until);
			behind_until = now;
		}
	}

	// ns charged and what for: messages in, datagrams out, the protocol's work (and its instructions); the events
	// that waited for the core and the longest wait; datagrams held until the core had sent them (Endpoint::out);
	// datagrams that left later than the core had sent them (the loop behind the core), by how much in all, and the
	// time it was behind (left_late); the most bytes held at once
	// clang-format off
#define NODE_CORE_COUNTS(X) \
	X(core_in) X(core_in_ns) X(core_out) X(core_out_ns) X(core_work_ns) X(core_instructions) X(core_waited) X(core_wait_most_ns) X(core_held) \
	X(core_late) X(core_late_ns) X(core_behind_ns) X(core_held_most_bytes)
	// clang-format on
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
	std::deque<std::pair<uint64_t, std::move_only_function<void()>>> waiting;  // since when, the event
	bool turn_set = false;  // a turn of the waiting scheduled (drain)
	bool in_turn = false;   // an event is being run, at turn_at on the core
	uint64_t turn_at = 0;
	uint64_t mark = 0;          // the loop's thread's instructions when its work was last charged
	uint64_t behind_until = 0;  // the loop's time behind the core is counted up to here (left_late)
	void drain();
	void charge_work();  // the protocol's work since mark, at the event's time
	// an event at t: its work charged as it sends and at its end (one within another: the outer's up to it first)
	template <class F> void turn(uint64_t t, F &&f)
	{
		const bool was = in_turn;
		const uint64_t was_at = turn_at;
		if (counts_work()) {
			if (was)
				charge_work();
			mark = device::thread_instructions();
		}
		in_turn = true;
		turn_at = t;
		f();
		if (counts_work())
			charge_work();
		in_turn = was;
		turn_at = was_at;
		if (!was && after_event)
			after_event();
	}
};

}  // namespace runtime
