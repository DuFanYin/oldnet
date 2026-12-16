// Clocks: the host's monotonic clock (the runtime calls it now_ns, runtime/net.h), a thread's CPU time and the
// instructions it retired, and sleeping on the monotonic clock.
#pragma once
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <ctime>

namespace base {

// CPU time of the calling thread (user and system), ns
inline uint64_t thread_cpu_ns()
{
	timespec ts;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

// The calling thread's counter of the instructions it retires in user mode (the host's, opened at its first use,
// closed when the thread ends); -1 if the host gives none (kernel.perf_event_paranoid above 2 and no CAP_PERFMON)
inline int thread_instructions_fd()
{
	struct Counter {
		int fd = -1;
		Counter()
		{
			perf_event_attr a;
			memset(&a, 0, sizeof(a));
			a.size = sizeof(a);
			a.type = PERF_TYPE_HARDWARE;
			a.config = PERF_COUNT_HW_INSTRUCTIONS;
			a.exclude_kernel = 1;
			a.exclude_hv = 1;
			fd = (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
		}
		~Counter()
		{
			if (fd >= 0)
				close(fd);
		}
	};
	thread_local Counter c;
	return c.fd;
}

// Instructions the calling thread retired in user mode so far: unlike its CPU time, not more when the host is busy
// (the core's other hardware thread, the memory). 0 if the host gives no counter (thread_instructions_fd)
inline uint64_t thread_instructions()
{
	const int fd = thread_instructions_fd();
	uint64_t n = 0;
	if (fd < 0 || read(fd, &n, sizeof(n)) != (ssize_t)sizeof(n))
		return 0;
	return n;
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
