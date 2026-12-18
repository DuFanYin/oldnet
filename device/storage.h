// The device's storage (docs/compute.md, Nodes as devices): it serves one request at a time, each in the first gap of
// the device's time from when it may start. A read or write takes StorageSpec::ns; one longer than the largest request
// is served piece by piece, others' requests between the pieces. Times are ns on one clock, as the core's (core.h).
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <utility>

#include "device/spec.h"

namespace device {

// The most one request to the storage carries: Linux's SD host driver (sdhci) caps a request at 512 KiB.
inline constexpr uint64_t storage_request = 512 << 10;

class StorageTimeline {
public:
	// a request of w ns that may start at t: it takes the first gap from t on that holds it; when it ends
	uint64_t reserve(uint64_t t, uint64_t w)
	{
		uint64_t s = t;
		auto it = first_after(t);
		for (; it != spans_.end() && it->first < s + w; ++it)
			s = std::max(s, it->second);
		if (w == 0)
			return s;
		const uint64_t e = s + w;
		const bool joins_next = it != spans_.end() && it->first == e;
		if (it != spans_.begin() && std::prev(it)->second == s) {
			auto before = std::prev(it);
			before->second = joins_next ? it->second : e;
			if (joins_next)
				spans_.erase(it);
		} else if (joins_next)
			it->first = s;
		else
			spans_.insert(it, { s, e });
		return e;
	}
	// a read or write of w ns that may start at t, its pieces (at most piece ns each; 0: one) back to back from t, each
	// in its gap: when the last ends
	uint64_t reserve_pieces(uint64_t t, uint64_t w, uint64_t piece)
	{
		while (w > 0) {
			const uint64_t p = piece ? std::min(w, piece) : w;
			t = reserve(t, p);
			w -= p;
		}
		return t;
	}
	void forget(uint64_t t)	// no request starts before t any more: what ended by then goes
	{
		while (!spans_.empty() && spans_.front().second <= t)
			spans_.pop_front();
	}
	void clear() { spans_.clear(); }

private:
	std::deque<std::pair<uint64_t, uint64_t>> spans_;	// the requests' [start, end), in order, touching ones merged

	// the first span that ends after t
	std::deque<std::pair<uint64_t, uint64_t>>::iterator first_after(uint64_t t)
	{
		return std::upper_bound(spans_.begin(), spans_.end(), t, [](uint64_t x, const std::pair<uint64_t, uint64_t> &s) { return x < s.second; });
	}
};

// the longest piece of a read or write: the largest request at the storage's rate (0: no rate, not cut)
inline uint64_t storage_piece_ns(const StorageSpec &s) { return s.ns(0, storage_request); }

}	// namespace device
