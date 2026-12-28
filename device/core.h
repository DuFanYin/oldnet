// The device's one core, which a node's protocol, the kernel's network work and the node's compute share. The
// protocol's and the kernel's work is high: it runs in the order it comes, before any low work. The compute is low: it
// runs when no high work does. Times are ns on one clock, the caller's.
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <utility>

namespace device {

// What a node's core is charged. All 0: nothing.
// - datagram_in_ns, datagram_out_ns: the kernel's work on a datagram taken in, and on one sent, once for each node that
//   it goes to.
// - instruction_ps: an instruction of the protocol's code, ps.
// - message_instructions: how many instructions of the protocol a message takes on average, for whoever reckons its
//   work instead of counting it. A layout's profile and a run's plan say it, from simulate --protocol-cost (0: not
//   said).
struct CoreCosts {
	uint64_t datagram_in_ns = 0, datagram_out_ns = 0, instruction_ps = 0, message_instructions = 0;
	bool is_charged() const { return datagram_in_ns > 0 || datagram_out_ns > 0 || instruction_ps > 0; }
	uint64_t ns_of(uint64_t instructions) const { return instructions * instruction_ps / 1000; }
	// A message taken in, with the protocol's average work on it.
	uint64_t message_in_ns() const { return datagram_in_ns + ns_of(message_instructions); }
};

class CoreTimeline {
public:
	// Charges high work that comes at `ready_at`. Returns when it ends.
	uint64_t add_high_work(uint64_t ready_at, uint64_t work_ns)
	{
		forget_until(std::min(low_work_starts_at_, ready_at));
		const uint64_t start = std::max(ready_at, free_at_);
		if (work_ns == 0)
			return start;
		if (!spans_.empty() && spans_.back().second == start)
			spans_.back().second = start + work_ns;
		else
			spans_.emplace_back(start, start + work_ns);
		return free_at_ = start + work_ns;
	}
	uint64_t free_at() const { return free_at_; }  // when the high work charged so far is done
	// When low work that may start at `ready_at` ends, if no more high work comes.
	uint64_t low_work_ends_at(uint64_t ready_at, uint64_t work_ns) const
	{
		uint64_t now = ready_at, left_ns = work_ns;
		for (auto span = first_span_after(ready_at); span != spans_.end(); ++span) {
			const auto [start, end] = *span;
			if (start >= now + left_ns)
				break;
			if (start > now)
				left_ns -= start - now;
			now = std::max(now, end);
		}
		return now + left_ns;
	}
	// How many ns of [from, until) no high work had the core.
	uint64_t idle_ns(uint64_t from, uint64_t until) const
	{
		if (until <= from)
			return 0;
		uint64_t busy_ns = 0;
		for (auto span = first_span_after(from); span != spans_.end() && span->first < until; ++span)
			busy_ns += std::min(span->second, until) - std::max(span->first, from);
		return until - from - busy_ns;
	}
	// Low work runs from `starts_at` on. No earlier time is asked of low_work_ends_at and idle_ns until
	// end_low_work: the high work that ended before it is forgotten.
	void begin_low_work(uint64_t starts_at) { low_work_starts_at_ = starts_at; }
	void end_low_work() { low_work_starts_at_ = UINT64_MAX; }

private:
	using Span = std::pair<uint64_t, uint64_t>;  // [start, end)
	std::deque<Span> spans_;                     // the high work's, in order, touching ones merged
	uint64_t free_at_ = 0;
	uint64_t low_work_starts_at_ = UINT64_MAX;

	void forget_until(uint64_t time)
	{
		while (!spans_.empty() && spans_.front().second <= time)
			spans_.pop_front();
	}
	// the first span that ends after `time`
	std::deque<Span>::const_iterator first_span_after(uint64_t time) const
	{
		return std::upper_bound(spans_.begin(), spans_.end(), time,
			[](uint64_t time, const Span &span) { return time < span.second; });
	}
};

}  // namespace device
