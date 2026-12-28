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
	uint64_t add_high_work(uint64_t t, uint64_t w)
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		return core_.add_high_work(t, w);
	}
	uint64_t free_at() const
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		return core_.free_at();
	}
	uint64_t low_work_end(uint64_t t, uint64_t w) const
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		return core_.low_work_end(t, w);
	}
	void begin_low_work(uint64_t t)
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		core_.begin_low_work(t);
	}
	void end_low_work()
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		core_.end_low_work();
	}

private:
	mutable std::mutex mutex_;
	device::CoreTimeline core_;
};

}  // namespace runtime
