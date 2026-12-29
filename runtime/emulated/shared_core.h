// The small device's one core (device/core.h) as two threads of a node's process use it: the loop's thread charges the
// protocol's work to it, and the compute's thread asks when its own work ends. One lock guards it.
#pragma once
#include <cstdint>
#include <mutex>

#include "device/core.h"

namespace runtime {

class SharedCore {
public:
	explicit SharedCore(const device::CoreCosts &core_costs = {})
		: costs(core_costs)
	{
	}
	const device::CoreCosts costs;

	// Each is device::CoreTimeline's.
	uint64_t add_high_work(uint64_t ready_at, uint64_t work_ns)
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		return core_.add_high_work(ready_at, work_ns);
	}
	uint64_t free_at() const
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		return core_.free_at();
	}
	uint64_t low_work_ends_at(uint64_t ready_at, uint64_t work_ns) const
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		return core_.low_work_ends_at(ready_at, work_ns);
	}
	void begin_low_work(uint64_t starts_at)
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		core_.begin_low_work(starts_at);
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
