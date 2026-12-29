// A small device's memory as its ops see it: what is in its cache, and how long an op takes. compute_device.h charges
// by it.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <list>
#include <map>

namespace runtime {

// The address ranges that the ops touched, at most max_bytes of them, the least recently used out first. A range larger
// than the cache streams through it and leaves nothing in it.
struct DeviceCache {
	size_t max_bytes = 0;
	// Puts the range in the cache, as the most recently used. Returns how many of its bytes were not there.
	[[nodiscard]] uint64_t touch(uintptr_t begin, uintptr_t end);
	void fill(uint64_t bytes);  // so many bytes of something else go through the cache
	void clear();

private:
	struct Range {
		uintptr_t begin, end;
	};
	std::list<Range> by_use_;                                     // the most recent first
	std::map<uintptr_t, std::list<Range>::iterator> by_address_;  // by where a range begins; they do not overlap
	size_t cached_bytes_ = 0;
	void evict(size_t max_kept_bytes);
};

// An op takes the device as long as its slowest resource: its compute, or its cold bytes at the memory's bandwidth,
// memory_gbs bytes a ns (0: the memory is not modelled). What running an op alone costs the host comes on top. So it is
// for work outside a graph too.
struct Roofline {
	uint64_t total_ns = 0;
	uint64_t memory_ns = 0;  // of the cold bytes alone
};
inline Roofline roofline(uint64_t compute_ns, uint64_t single_op_ns, uint64_t cold_bytes, double memory_gbs)
{
	const uint64_t memory_ns =
		memory_gbs > 0 ? static_cast<uint64_t>(static_cast<double>(cold_bytes) / memory_gbs) : 0;
	return { .total_ns = single_op_ns + std::max(compute_ns, memory_ns), .memory_ns = memory_ns };
}

inline uint64_t DeviceCache::touch(uintptr_t begin, uintptr_t end)
{
	if (end <= begin)
		return 0;
	// The ranges that overlap this one become one with it.
	uint64_t cached_bytes = 0;
	uintptr_t joined_begin = begin, joined_end = end;
	auto it = by_address_.upper_bound(begin);
	if (it != by_address_.begin())
		--it;
	while (it != by_address_.end() && it->first < end) {
		const Range range = *it->second;
		if (range.end <= begin) {
			++it;
			continue;
		}
		cached_bytes += std::min(range.end, end) - std::max(range.begin, begin);
		joined_begin = std::min(joined_begin, range.begin);
		joined_end = std::max(joined_end, range.end);
		cached_bytes_ -= range.end - range.begin;
		by_use_.erase(it->second);
		it = by_address_.erase(it);
	}
	const uint64_t cold = (end - begin) - cached_bytes;
	if (joined_end - joined_begin > max_bytes) {  // it streams through the cache
		clear();
		return cold;
	}
	by_use_.push_front({ joined_begin, joined_end });
	by_address_[joined_begin] = by_use_.begin();
	cached_bytes_ += joined_end - joined_begin;
	evict(max_bytes);
	return cold;
}

inline void DeviceCache::fill(uint64_t bytes) { evict(bytes >= max_bytes ? 0 : max_bytes - bytes); }

inline void DeviceCache::evict(size_t max_kept_bytes)
{
	while (cached_bytes_ > max_kept_bytes) {
		const Range range = by_use_.back();
		by_address_.erase(range.begin);
		cached_bytes_ -= range.end - range.begin;
		by_use_.pop_back();
	}
}

inline void DeviceCache::clear()
{
	by_use_.clear();
	by_address_.clear();
	cached_bytes_ = 0;
}

}  // namespace runtime
