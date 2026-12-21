// The device's memory as an op sees it: what its cache holds (DeviceCache), and how long an op takes on the device
// (roofline). Numbers only: the host's model of it is model/run/pad.h's.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <list>
#include <map>

namespace device {

// The device's cache: the address ranges the ops touched, least recently used out first, holding at most cap
// bytes. A range larger than the cache streams through it and leaves nothing (nor anything else) in it.
struct DeviceCache {
	size_t cap = 0;
	// of [lo, hi), the bytes not in the cache; then [lo, hi) is in it, the most recently used
	uint64_t touch(uintptr_t lo, uintptr_t hi);
	void fill(uint64_t bytes);	// bytes of something else go through it (work outside graphs)
	void clear();

private:
	struct Range {
		uintptr_t lo, hi;
	};
	std::list<Range> lru;					// the most recent first
	std::map<uintptr_t, std::list<Range>::iterator> at;	// by lo; the ranges do not overlap
	size_t size = 0;
	void evict(size_t keep);	// least recent out until at most keep bytes are held
};

// One rule for every op and all work outside a graph: on the device it takes as long as its slowest resource, its
// compute or reading its cold bytes from memory at gbs (GB/s, bytes a ns; 0: memory not modelled), and over besides
// (running an op alone, on the host)
inline uint64_t roofline(uint64_t compute, uint64_t over, uint64_t cold, double gbs)
{
	const uint64_t mem = gbs > 0 ? (uint64_t)(cold / gbs) : 0;
	return over + std::max(compute, mem);
}

// the bytes a copy moves through memory: each read, then written (a KV cache's snapshot, and its restore)
inline uint64_t copied(uint64_t bytes) { return 2 * bytes; }

inline uint64_t DeviceCache::touch(uintptr_t lo, uintptr_t hi)
{
	if (hi <= lo)
		return 0;
	// the ranges held that overlap [lo, hi): what of it is in the cache; they and it become one range
	uint64_t held = 0;
	uintptr_t a = lo, b = hi;
	auto it = at.upper_bound(lo);
	if (it != at.begin())
		--it;
	while (it != at.end() && it->first < hi) {
		const Range r = *it->second;
		if (r.hi <= lo) {
			++it;
			continue;
		}
		held += std::min(r.hi, hi) - std::max(r.lo, lo);
		a = std::min(a, r.lo);
		b = std::max(b, r.hi);
		size -= r.hi - r.lo;
		lru.erase(it->second);
		it = at.erase(it);
	}
	const uint64_t cold = (hi - lo) - held;
	if (b - a > cap) {		// it streams through the cache
		clear();
		return cold;
	}
	lru.push_front({ a, b });
	at[a] = lru.begin();
	size += b - a;
	evict(cap);
	return cold;
}

inline void DeviceCache::fill(uint64_t bytes)
{
	evict(bytes >= cap ? 0 : cap - bytes);
}

inline void DeviceCache::evict(size_t keep)
{
	while (size > keep) {
		const Range r = lru.back();
		at.erase(r.lo);
		size -= r.hi - r.lo;
		lru.pop_back();
	}
}

inline void DeviceCache::clear()
{
	lru.clear();
	at.clear();
	size = 0;
}

}	// namespace device
