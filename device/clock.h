// The clocks of a run: the device's, which the runtime goes by (device_ns), the host's monotonic clock that it is made
// from, and a thread's CPU time and retired instructions.
#pragma once
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>

namespace device {

// The calling thread's CPU time (user and system), ns.
inline uint64_t thread_cpu_ns()
{
	timespec time;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time);
	return (uint64_t)time.tv_sec * 1000000000ull + time.tv_nsec;
}

// The instructions and the cycles that the calling thread has retired in user mode, from the host's counters
// (perf_event_open). A counter that the host does not give (kernel.perf_event_paranoid above 2 and no CAP_PERFMON)
// reads 0. The cycles are more when the host is busy, the instructions are not.
class ThreadCounters {
public:
	struct Reading {
		uint64_t instructions = 0, cycles = 0;
	};
	ThreadCounters()
	{
		instructions_.open(PERF_COUNT_HW_INSTRUCTIONS);
		cycles_.open(PERF_COUNT_HW_CPU_CYCLES);
	}
	~ThreadCounters()
	{
		instructions_.close();
		cycles_.close();
	}
	ThreadCounters(const ThreadCounters &) = delete;
	ThreadCounters &operator=(const ThreadCounters &) = delete;
	bool can_count_instructions_and_cycles() const { return instructions_.fd >= 0 && cycles_.fd >= 0; }
	bool can_count_instructions() const { return instructions_.fd >= 0; }
	Reading read() const { return { instructions_.read(), cycles_.read() }; }
	uint64_t instructions() const { return instructions_.read(); }

private:
	struct Counter {
		int fd = -1;
		void open(uint64_t config)
		{
			perf_event_attr attributes;
			memset(&attributes, 0, sizeof(attributes));
			attributes.size = sizeof(attributes);
			attributes.type = PERF_TYPE_HARDWARE;
			attributes.config = config;
			attributes.exclude_kernel = 1;
			attributes.exclude_hv = 1;
			fd = (int)syscall(SYS_perf_event_open, &attributes, 0, -1, -1, 0);
		}
		void close()
		{
			if (fd >= 0)
				::close(fd);
			fd = -1;
		}
		// By a system call: a read in user mode (rdpmc) counts some instructions more when the host is busy.
		uint64_t read() const
		{
			uint64_t count = 0;
			if (fd < 0 || ::read(fd, &count, sizeof(count)) != (ssize_t)sizeof(count))
				return 0;
			return count;
		}
	};
	Counter instructions_, cycles_;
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
	return (uint64_t)time.tv_sec * 1000000000ull + time.tv_nsec;
}

// The device's time goes `dilation` times slower than the host's from origin_ns on (the plan's log_t0, the same in
// every process of the run). A time is converted only where it crosses into the host's kernel. dilate is called before
// the process starts a thread.
struct RunClock {
	uint64_t origin_ns = 0;
	double dilation = 1;
};
inline RunClock run_clock;
inline void dilate(uint64_t origin_ns, double dilation) { run_clock = { origin_ns, dilation }; }

// A length of one clock's time as the other clock measures it, ns. It may be below 0.
inline int64_t host_duration(int64_t device_duration_ns)
{
	return run_clock.dilation == 1 ? device_duration_ns
				       : std::llround((double)device_duration_ns * run_clock.dilation);
}
inline int64_t device_duration(int64_t host_duration_ns)
{
	return run_clock.dilation == 1 ? host_duration_ns : std::llround((double)host_duration_ns / run_clock.dilation);
}

// A time of one clock, as the other clock reads it.
inline uint64_t host_at(uint64_t device_time_ns)
{
	return run_clock.origin_ns + (uint64_t)host_duration((int64_t)(device_time_ns - run_clock.origin_ns));
}
inline uint64_t device_at(uint64_t host_time_ns)
{
	return run_clock.origin_ns + (uint64_t)device_duration((int64_t)(host_time_ns - run_clock.origin_ns));
}

// ns, the same in every process of the run.
inline uint64_t device_ns() { return device_at(host_ns()); }

// Waits ns of the device's time. A signal does not end the wait.
inline void sleep_ns(uint64_t ns)
{
	const int64_t host_wait_ns = host_duration((int64_t)ns);
	timespec left = { (time_t)(host_wait_ns / 1000000000), (long)(host_wait_ns % 1000000000) };
	while (clock_nanosleep(CLOCK_MONOTONIC, 0, &left, &left) == EINTR) {
	}
}

}  // namespace device
