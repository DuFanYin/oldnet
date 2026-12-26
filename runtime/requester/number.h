// What a requester's process takes for the greatest number used before it (Requester::start): the time, in tenths of a
// second, given once that tenth is over. One that begins after this one has sent anything so takes a later one, however
// this one ended: on one machine no two requests have one number, across its restarts too, as long as its clock is not set
// back.
// Of 32 bits: they come round every 13 years.
#pragma once
#include <chrono>
#include <cstdint>
#include <ratio>
#include <thread>

namespace runtime {

inline uint32_t number_by_clock()
{
	using Tenths = std::chrono::duration<int64_t, std::deci>;
	const auto t = std::chrono::floor<Tenths>(std::chrono::system_clock::now());
	std::this_thread::sleep_until(t + Tenths(1));
	return (uint32_t)t.time_since_epoch().count();
}

}	// namespace runtime
