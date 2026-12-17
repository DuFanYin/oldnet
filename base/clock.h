// Clocks: the device's clock (the runtime calls it now_ns, runtime/net.h) and the host's monotonic clock it is made
// of, a thread's CPU time and the instructions it retired, and sleeping on the device's clock.
#pragma once
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <cmath>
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

// CLOCK_MONOTONIC, ns: the host's, shared by all processes of the host
inline uint64_t host_ns()
{
	timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

// The run's clock (docs/emulator.md, "Time dilation"). A process of a run d times slower than its devices keeps the
// device's time: its clock runs d times slower than the host's from the run's origin t0 (the plan's log_t0, one for
// every process of the run), so every time it reads, waits for or reports is the device's, and nothing that reads the
// clock knows of d. Set once, before the process starts a thread (dilate); not dilated (d = 1), the device's clock is
// the host's, and every conversion below is the identity. A time is converted only where it crosses into the host's
// kernel: a wait's length, an absolute deadline, a time the kernel stamped.
struct RunClock {
	uint64_t t0 = 0;
	double d = 1;
};
inline RunClock run_clock;
inline void dilate(uint64_t t0, double d) { run_clock = { t0, d }; }

// a time of the host's clock as the device's clock reads it, and the other way
inline uint64_t device_at(uint64_t host)
{
	if (run_clock.d == 1)
		return host;
	return (uint64_t)((int64_t)run_clock.t0 + std::llround((double)((int64_t)host - (int64_t)run_clock.t0) / run_clock.d));
}
inline uint64_t host_at(uint64_t device)
{
	if (run_clock.d == 1)
		return device;
	return (uint64_t)((int64_t)run_clock.t0 + std::llround((double)((int64_t)device - (int64_t)run_clock.t0) * run_clock.d));
}

// a length of the device's time as the host waits it (ns, ms: a timeout below 0, none, stays), and a length of the
// host's time as the device's clock counts it
inline uint64_t host_span(uint64_t ns) { return run_clock.d == 1 ? ns : (uint64_t)std::llround((double)ns * run_clock.d); }
inline int host_ms(int ms) { return run_clock.d == 1 || ms <= 0 ? ms : (int)std::ceil(ms * run_clock.d); }
inline uint64_t device_span(uint64_t ns) { return run_clock.d == 1 ? ns : (uint64_t)std::llround((double)ns / run_clock.d); }

// the device's clock, ns: one for every process of the run (the traces' clock)
inline uint64_t device_ns() { return device_at(host_ns()); }

// waits ns of the device's time, signals or not
inline void sleep_ns(uint64_t ns)
{
	const uint64_t h = host_span(ns);
	timespec ts = { (time_t)(h / 1000000000ull), (long)(h % 1000000000ull) };
	while (clock_nanosleep(CLOCK_MONOTONIC, 0, &ts, &ts) == EINTR) {	// a signal: sleep the rest
	}
}

}	// namespace base
