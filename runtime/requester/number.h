// The number that a requester's process takes for the highest one that the requester used before (Requester::start).
//
// It is the time in tenths of a second, given once that tenth is over. So a process that begins after this one has sent
// anything takes a higher one, however this one ended: on one machine no two requests of a requester have the same
// number, across restarts too, as long as the clock is not set back. The number has 32 bits, which last for 13 years.
#pragma once
#include <chrono>
#include <cstdint>
#include <ratio>
#include <thread>

namespace runtime {

inline uint32_t number_by_clock()
{
	using Tenths = std::chrono::duration<int64_t, std::deci>;
	const auto this_tenth = std::chrono::floor<Tenths>(std::chrono::system_clock::now());
	std::this_thread::sleep_until(this_tenth + Tenths(1));
	return (uint32_t)this_tenth.time_since_epoch().count();
}

}  // namespace runtime
