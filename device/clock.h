// The clocks of a run: the device's, which the runtime goes by (device_ns), the host's monotonic clock that it is made
// from, and a thread's CPU time and retired instructions.
#pragma once
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <ctime>

#include "common/file_descriptor.h"
#include "common/numbers.h"

namespace device {

// The kernel's times, ns.
inline uint64_t to_ns(const timespec &time)
{
	return static_cast<uint64_t>(time.tv_sec * common::ns_per_s + time.tv_nsec);
}
inline uint64_t to_ns(const timeval &time)
{
	return static_cast<uint64_t>(time.tv_sec * common::ns_per_s + time.tv_usec * 1000);
}

inline timespec to_timespec(std::integral auto ns)
{
	const int64_t all = common::narrow<int64_t>(ns);
	return { .tv_sec = all / common::ns_per_s, .tv_nsec = all % common::ns_per_s };
}

// The calling thread's CPU time (user and system), ns.
inline uint64_t thread_cpu_ns()
{
	timespec time;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time);
	return to_ns(time);
}

// The instructions and the cycles that the calling thread has retired in user mode, from the host's counters
// (perf_event_open). A counter that the host does not give (kernel.perf_event_paranoid above 2 and no CAP_PERFMON)
// reads 0. The cycles are more when the host is busy, the instructions are not.
class ThreadCounters {
public:
	struct Reading {
		uint64_t instructions = 0, cycles = 0;
	};
	bool can_count_instructions_and_cycles() const { return instructions_.is_open() && cycles_.is_open(); }
	bool can_count_instructions() const { return instructions_.is_open(); }
	Reading read() const { return { count_of(instructions_), count_of(cycles_) }; }
	uint64_t instructions() const { return count_of(instructions_); }

private:
	// A counter of the calling thread's. Not open: the host does not give it.
	static common::FileDescriptor open_counter(uint64_t config)
	{
		perf_event_attr attributes;
		memset(&attributes, 0, sizeof(attributes));
		attributes.size = sizeof(attributes);
		attributes.type = PERF_TYPE_HARDWARE;
		attributes.config = config;
		attributes.exclude_kernel = 1;
		attributes.exclude_hv = 1;
		return common::FileDescriptor(
			common::narrow<int>(syscall(SYS_perf_event_open, &attributes, 0, -1, -1, 0)));
	}
	// By a system call: a read in user mode (rdpmc) counts some instructions more when the host is busy.
	static uint64_t count_of(const common::FileDescriptor &counter)
	{
		uint64_t count = 0;
		if (!counter.is_open() ||
			::read(counter.number(), &count, sizeof(count)) != static_cast<ssize_t>(sizeof(count)))
			return 0;
		return count;
	}
	const common::FileDescriptor instructions_ = open_counter(PERF_COUNT_HW_INSTRUCTIONS);
	const common::FileDescriptor cycles_ = open_counter(PERF_COUNT_HW_CPU_CYCLES);
};

// The calling thread's, opened at its first use and closed when it ends.
inline const ThreadCounters &thread_counters()
{
	thread_local ThreadCounters counters;
	return counters;
}

// 0: the host gives no counter.
inline uint64_t thread_instructions() { return thread_counters().instructions(); }

// CLOCK_MONOTONIC, ns, which every process of the host shares.
inline uint64_t host_ns()
{
	timespec time;
	clock_gettime(CLOCK_MONOTONIC, &time);
	return to_ns(time);
}

// The device's time goes `dilation` times slower than the host's from origin_ns on (the plan's log_t0, the same in
// every process of the run). A time is converted only where it crosses into the host's kernel. set_run_clock is called
// before the process starts a thread.
struct RunClock {
	uint64_t origin_ns = 0;
	double dilation = 1;
};
inline RunClock run_clock;
inline void set_run_clock(uint64_t origin_ns, double dilation) { run_clock = { origin_ns, dilation }; }

// A length of one clock's time as the other clock measures it, ns. It may be below 0.
inline int64_t host_duration(int64_t device_duration_ns)
{
	return run_clock.dilation == 1 ? device_duration_ns
				       : std::llround(static_cast<double>(device_duration_ns) * run_clock.dilation);
}
inline int64_t device_duration(int64_t host_duration_ns)
{
	return run_clock.dilation == 1 ? host_duration_ns
				       : std::llround(static_cast<double>(host_duration_ns) / run_clock.dilation);
}

// A time of one clock, as the other clock reads it.
inline uint64_t host_at(uint64_t device_time_ns)
{
	return run_clock.origin_ns +
		static_cast<uint64_t>(host_duration(static_cast<int64_t>(device_time_ns - run_clock.origin_ns)));
}
inline uint64_t device_at(uint64_t host_time_ns)
{
	return run_clock.origin_ns +
		static_cast<uint64_t>(device_duration(static_cast<int64_t>(host_time_ns - run_clock.origin_ns)));
}

// ns, the same in every process of the run.
inline uint64_t device_ns() { return device_at(host_ns()); }

// How long the host waits while ns of the device's time go by.
inline std::chrono::nanoseconds host_wait(uint64_t ns)
{
	return std::chrono::nanoseconds(host_duration(common::narrow<int64_t>(ns)));
}

// Waits ns of the device's time. A signal does not end the wait.
inline void sleep_ns(uint64_t ns)
{
	timespec left = to_timespec(host_wait(ns).count());
	while (clock_nanosleep(CLOCK_MONOTONIC, 0, &left, &left) == EINTR) {
	}
}

}  // namespace device
