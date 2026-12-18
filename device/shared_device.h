// A device that several threads of the host's process use (the runtime's node: its loop's thread charges its core the
// protocol's work, its compute's thread asks when its own work ends, and the threads that read or write its storage
// wait their turns there): its one core (core.h) and its storage (storage.h), with what they are charged by, one lock.
#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <mutex>

#include "device/clock.h"
#include "device/core.h"
#include "device/spec.h"
#include "device/storage.h"

namespace device {

class SharedDevice {
public:
	SharedDevice(const CoreCosts &c, const StorageSpec &s) : costs(c), storage(s) {}
	const CoreCosts costs;
	const StorageSpec storage;

	// its core, as CoreTimeline's
	uint64_t high(uint64_t t, uint64_t w)
	{
		std::lock_guard<std::mutex> l(mu);
		return core_.high(t, w);
	}
	uint64_t free_at() const
	{
		std::lock_guard<std::mutex> l(mu);
		return core_.free_at();
	}
	uint64_t low_end(uint64_t t, uint64_t w) const
	{
		std::lock_guard<std::mutex> l(mu);
		return core_.low_end(t, w);
	}
	void low_from(uint64_t t)
	{
		std::lock_guard<std::mutex> l(mu);
		core_.low_from(t);
	}
	void low_none()
	{
		std::lock_guard<std::mutex> l(mu);
		core_.low_none();
	}

	// its storage: a read or write of ns that may start at t, its pieces back to back from t, with no thread waiting
	// for it (the compute's padding adds it to when its work is done): when it ends
	uint64_t storage_reserve(uint64_t t, uint64_t ns)
	{
		const uint64_t piece = storage_piece_ns(storage);
		std::lock_guard<std::mutex> l(mu);
		forget(t);
		const uint64_t end = storage_.reserve_pieces(t, ns, piece);
		counts_.pieces += piece && ns ? (ns + piece - 1) / piece : ns ? 1 : 0;
		counts_.waited_ns += end - t - ns;
		return end;
	}
	// ... one this thread waits for: ops reads or writes of bytes, of which the host spent host_ns just now. Each piece
	// is asked once the one before has ended, from then; sleep(until) waits until then on the device's clock, and
	// false (it was stopped meanwhile) stops this too. Nothing to wait for: true at once
	bool storage_wait(uint64_t ops, uint64_t bytes, uint64_t host_ns, const std::function<bool(uint64_t)> &sleep = sleep_until)
	{
		if (!storage.on())
			return true;
		const uint64_t all = storage.ns(ops, bytes), piece = storage_piece_ns(storage);
		uint64_t left = all > host_ns ? all - host_ns : 0, t = device_ns();
		while (left > 0) {
			const uint64_t p = piece ? std::min(left, piece) : left;
			uint64_t end;
			{
				std::lock_guard<std::mutex> l(mu);
				forget(t);
				end = storage_.reserve(t, p);
				counts_.pieces++;
				counts_.waited_ns += end - p - t;
			}
			if (!sleep(end))
				return false;
			t = end;
			left -= p;
		}
		return true;
	}
	static bool sleep_until(uint64_t t)
	{
		if (const uint64_t now = device_ns(); t > now)
			sleep_ns(t - now);
		return true;
	}
	// its storage's pieces so far, and the ns they waited for others'
	struct StorageCounts {
		uint64_t pieces = 0, waited_ns = 0;
	};
	StorageCounts storage_counts() const
	{
		std::lock_guard<std::mutex> l(mu);
		return counts_;
	}

private:
	mutable std::mutex mu;
	CoreTimeline core_;
	StorageTimeline storage_;
	StorageCounts counts_;
	void forget(uint64_t t) { storage_.forget(std::min(t, device_ns())); }	// a thread's time may run ahead of the clock
};

}	// namespace device
