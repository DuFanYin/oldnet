// The device's one core (docs/compute.md, Nodes as devices), which a node's protocol, the kernel's network work and its
// compute share. The protocol's and the kernel's work is high: it runs first come, first served, as soon as the core has
// done the high work before it, and before any low work (the device's kernel takes a datagram before any thread runs, and
// a protocol thread woken by one preempts a computing thread at once). The compute is low: it runs when no high work
// does. Times are ns on one clock: the simulation's (simulator/cluster/simulation_environment.h, Machine), or the host's monotonic
// clock (shared_device.h: the runtime's node, its endpoint and its compute's padding, model/run/pad.h).
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <utility>

namespace device {

// What a node's core is charged, on its clock: the kernel's work on a datagram the node takes in (receiving and reading
// it) and on one it sends (once to each node it goes to), ns; and the protocol's own work, by the instructions its code
// retires, at what one takes the device's core (instruction_ps, ps: the host's cycles an instruction of the protocol's
// code, measured, at the device's clock). The runtime counts each event's instructions; where the work is reckoned
// before it is done (the protocol's decisions: Link::core) or not counted (the simulation, whose time cannot hang on
// the host's counts) a message stands for its average (message_instructions: the protocol's on a layout, as simulate
// --protocol-cost counts it, which a layout's profile and a run's plan say; 0: not reckoned). All 0: nothing is charged.
struct CoreCosts {
	uint64_t in = 0, out = 0, instruction_ps = 0, message_instructions = 0;
	bool on() const { return in > 0 || out > 0 || instruction_ps > 0; }
	uint64_t of(uint64_t instructions) const { return instructions * instruction_ps / 1000; }	// ns
	uint64_t message_in() const { return in + of(message_instructions); }	// a message taken in, its average with it
};

class CoreTimeline {
public:
	// high work of w ns that comes at t: it starts once the high work before it is done; when it ends
	uint64_t high(uint64_t t, uint64_t w)
	{
		forget(std::min(low_from_, t));
		const uint64_t s = std::max(t, end_);
		if (w == 0)
			return s;
		if (!spans_.empty() && spans_.back().second == s)
			spans_.back().second = s + w;
		else
			spans_.emplace_back(s, s + w);
		return end_ = s + w;
	}
	uint64_t free_at() const { return end_; }	// when the high work charged so far is done
	// low work of w ns that may start at t: when it ends, the high work charged so far having the core first
	uint64_t low_end(uint64_t t, uint64_t w) const
	{
		uint64_t at = t, left = w;
		for (auto it = first_after(t); it != spans_.end(); ++it) {
			const auto [a, b] = *it;
			if (a >= at + left)
				break;
			if (a > at)
				left -= a - at;
			at = std::max(at, b);
		}
		return at + left;
	}
	// of [t0, t1), the ns no high work had the core (the low work done there, had it run throughout)
	uint64_t idle(uint64_t t0, uint64_t t1) const
	{
		if (t1 <= t0)
			return 0;
		uint64_t busy = 0;
		for (auto it = first_after(t0); it != spans_.end() && it->first < t1; ++it)
			busy += std::min(it->second, t1) - std::max(it->first, t0);
		return t1 - t0 - busy;
	}
	// low work runs from t on (the earliest time it is asked of: low_end, idle), or none does: the high work that
	// ended before then is not kept
	void low_from(uint64_t t) { low_from_ = t; }
	void low_none() { low_from_ = UINT64_MAX; }

private:
	std::deque<std::pair<uint64_t, uint64_t>> spans_;	// the high work's [start, end), in order, touching ones merged
	uint64_t end_ = 0;
	uint64_t low_from_ = UINT64_MAX;

	void forget(uint64_t t)
	{
		while (!spans_.empty() && spans_.front().second <= t)
			spans_.pop_front();
	}
	// the first span that ends after t
	std::deque<std::pair<uint64_t, uint64_t>>::const_iterator first_after(uint64_t t) const
	{
		return std::upper_bound(spans_.begin(), spans_.end(), t, [](uint64_t x, const std::pair<uint64_t, uint64_t> &s) { return x < s.second; });
	}
};

}	// namespace device
