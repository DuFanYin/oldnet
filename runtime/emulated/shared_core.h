// The small device's one core (device/core.h) as two threads of a node's process use it: the loop's thread charges the
// protocol's work to it, and the compute's thread asks when its own work ends. One lock guards it.
#pragma once
#include <cstdint>
#include <mutex>

#include "device/core.h"

namespace runtime {

class SharedCore {
public:
	explicit SharedCore(const device::CoreCosts &costs = {})
		: costs(costs)
	{
	}
	const device::CoreCosts costs;

	// Each is device::CoreTimeline's.
	uint64_t high(uint64_t t, uint64_t w)
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		return core_.high(t, w);
	}
	uint64_t free_at() const
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		return core_.free_at();
	}
	uint64_t low_end(uint64_t t, uint64_t w) const
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		return core_.low_end(t, w);
	}
	void low_from(uint64_t t)
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		core_.low_from(t);
	}
	void low_none()
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		core_.low_none();
	}

private:
	mutable std::mutex mutex_;
	device::CoreTimeline core_;
};

}  // namespace runtime
