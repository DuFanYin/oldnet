// How a test waits for another thread, and bounds from above what a run takes, on a host that may be busy with other
// work. No test takes for granted how far another thread comes in some time, or how soon its own goes on.
#pragma once
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <fstream>
#include <string>
#include <thread>
#include <utility>

#include "device/clock.h"

namespace tests {

// Returns whether the condition comes to hold. Only a test that fails waits the whole minute.
template <class Condition> bool wait_until(Condition &&holds)
{
	const uint64_t end = device::device_ns() + 60'000'000'000;
	while (!holds()) {
		if (device::device_ns() > end)
			return false;
		device::sleep_ns(200'000);
	}
	return true;
}

// Whether a thread of this process sleeps, as the kernel says: it waits for a lock, a condition or a time. One that
// only has no CPU does not sleep.
inline bool is_asleep(pid_t thread)
{
	std::ifstream file("/proc/self/task/" + std::to_string(thread) + "/stat");
	std::string line;
	std::getline(file, line);
	const size_t name_end = line.rfind(')');
	return name_end != std::string::npos && line.compare(name_end, 3, ") S") == 0;
}

// A thread that is to wait for something in the middle of its work.
class WaitingThread {
public:
	template <class Work> explicit WaitingThread(Work &&work)
		: thread_([this, work = std::forward<Work>(work)] {
			  id_ = gettid();
			  work();
			  has_ended_ = true;
		  })
	{
	}
	WaitingThread(const WaitingThread &) = delete;
	WaitingThread &operator=(const WaitingThread &) = delete;

	// Returns once it waits. False: it ended, and did not wait.
	bool comes_to_wait() const
	{
		return wait_until([&] { return has_ended_ || (id_ && is_asleep(id_)); }) && !has_ended_;
	}
	void join() { thread_.join(); }

private:
	std::atomic<pid_t> id_{ 0 };
	std::atomic<bool> has_ended_{ false };
	std::thread thread_;
};

// Whether a run comes out, once in many, as on a host with nothing else to do. run() does it once, and says whether it
// did. A busy host only adds to what a run takes, in time or in instructions. So what takes too much by itself never
// comes out so.
template <class Run> bool is_once_undisturbed(Run &&run)
{
	for (int i = 0; i < 200; i++)
		if (run())
			return true;
	return false;
}

}  // namespace tests
