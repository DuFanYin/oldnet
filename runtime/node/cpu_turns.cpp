#include "runtime/node/cpu_turns.h"

#include "device/clock.h"

namespace runtime {

void CpuTurns::update_first_waiting()
{
	first_waiting_.store(waiting_.empty() ? UINT64_MAX : waiting_.begin()->first, std::memory_order_relaxed);
}

void CpuTurns::lock(uint64_t claim)
{
	std::unique_lock<std::mutex> lock(mutex_);
	take_turn(claim, lock);
}

void CpuTurns::take_turn(uint64_t claim, std::unique_lock<std::mutex> &lock)
{
	const std::pair<uint64_t, uint64_t> mine{ claim, asked_count_++ };
	waiting_.insert(mine);
	update_first_waiting();
	changed_.wait(lock, [&] { return !is_held_ && *waiting_.begin() == mine; });
	waiting_.erase(waiting_.begin());
	is_held_ = true;
	holder_.store(claim, std::memory_order_relaxed);
	update_first_waiting();
}

void CpuTurns::unlock()
{
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		is_held_ = false;
	}
	changed_.notify_all();
}

void CpuTurns::yield()
{
	std::unique_lock<std::mutex> lock(mutex_);
	is_held_ = false;
	changed_.notify_all();  // they look once this one waits too
	take_turn(holder_.load(std::memory_order_relaxed), lock);
}

void CpuHold::release()
{
	is_held_ = false;
	turns_.unlock();
}

uint64_t CpuHold::take()
{
	const uint64_t since = device::device_ns();
	turns_.lock(claim_);
	is_held_ = true;
	return device::device_ns() - since;
}

}  // namespace runtime
