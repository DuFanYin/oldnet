#include "runtime/turns.h"

void Turns::lock(uint64_t claim)
{
	std::unique_lock<std::mutex> g(mu);
	const std::pair<uint64_t, uint64_t> me{ claim, next++ };
	waiting.insert(me);
	note_first();
	cv.wait(g, [&] { return !held && *waiting.begin() == me; });
	waiting.erase(waiting.begin());
	held = true;
	holder.store(claim, std::memory_order_relaxed);
	note_first();
}

void Turns::unlock()
{
	{
		std::lock_guard<std::mutex> g(mu);
		held = false;
	}
	cv.notify_all();
}

void Turns::yield()
{
	const uint64_t claim = holder.load(std::memory_order_relaxed);
	unlock();
	lock(claim);
}
