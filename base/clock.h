// Clocks: the host's monotonic clock (the runtime calls it now_ns, runtime/net.h), a thread's CPU time,
// and sleeping on the monotonic clock.
#pragma once
#include <cerrno>
#include <cstdint>
#include <ctime>

namespace base {

// CPU time of the calling thread (user and system), ns
inline uint64_t thread_cpu_ns()
{
	timespec ts;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

// CLOCK_MONOTONIC, ns: shared by all nodes of the host (the traces' clock)
inline uint64_t mono_ns()
{
	timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

// waits ns (CLOCK_MONOTONIC), signals or not
inline void sleep_ns(uint64_t ns)
{
	timespec ts = { (time_t)(ns / 1000000000ull), (long)(ns % 1000000000ull) };
	while (clock_nanosleep(CLOCK_MONOTONIC, 0, &ts, &ts) == EINTR) {	// a signal: sleep the rest
	}
}

}	// namespace base
