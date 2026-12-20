// Clocks: the device's clock (device_ns, which the runtime goes by) and the host's monotonic clock it is made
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

namespace device {

// CPU time of the calling thread (user and system), ns
inline uint64_t thread_cpu_ns()
{
	timespec ts;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

// The calling thread's instructions and cycles retired in user mode, from the host's counters (perf_event_open, opened
// at the thread's first use, closed when it ends), each read by a system call: read in user mode instead (rdpmc), the
// same op counted tens of instructions more now and then, more as the host was busier, which the counts are meant not
// to be. None (0) where the host gives none (kernel.perf_event_paranoid above 2 and no CAP_PERFMON). Unlike CPU time,
// the instructions are not more when the host is busy (the core's other hardware thread, the memory); the cycles are.
class ThreadCounters {
public:
	struct Reading {
		uint64_t instructions = 0, cycles = 0;
	};
	ThreadCounters()
	{
		instr.open(PERF_COUNT_HW_INSTRUCTIONS);
		cyc.open(PERF_COUNT_HW_CPU_CYCLES);
	}
	~ThreadCounters()
	{
		instr.close();
		cyc.close();
	}
	ThreadCounters(const ThreadCounters &) = delete;
	ThreadCounters &operator=(const ThreadCounters &) = delete;
	bool on() const { return instr.fd >= 0 && cyc.fd >= 0; }
	bool counts_instructions() const { return instr.fd >= 0; }
	Reading read() const { return { instr.read(), cyc.read() }; }
	uint64_t instructions() const { return instr.read(); }

private:
	struct Counter {
		int fd = -1;
		void open(uint64_t config)
		{
			perf_event_attr a;
			memset(&a, 0, sizeof(a));
			a.size = sizeof(a);
			a.type = PERF_TYPE_HARDWARE;
			a.config = config;
			a.exclude_kernel = 1;
			a.exclude_hv = 1;
			fd = (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
		}
		void close()
		{
			if (fd >= 0)
				::close(fd);
			fd = -1;
		}
		uint64_t read() const
		{
			uint64_t n = 0;
			if (fd < 0 || ::read(fd, &n, sizeof(n)) != (ssize_t)sizeof(n))
				return 0;
			return n;
		}
	};
	Counter instr, cyc;
};

// the calling thread's counters
inline const ThreadCounters &thread_counters()
{
	thread_local ThreadCounters c;
	return c;
}

// Instructions the calling thread retired in user mode so far (ThreadCounters); 0 if the host gives no counter
inline uint64_t thread_instructions() { return thread_counters().instructions(); }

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

}	// namespace device
