// Small helpers shared by the engine: fatal errors, formatted strings, clocks.
#pragma once
#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>

[[noreturn]] inline void die(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	fprintf(stderr, "%s: ", program_invocation_short_name);
	vfprintf(stderr, fmt, ap);
	fprintf(stderr, "\n");
	va_end(ap);
	exit(1);
}

inline std::string strf(const char *fmt, ...)
{
	char buf[1024];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	return buf;
}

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

// Emulating a slower CPU (the design notes): keep this CPU busy for ns, as the slower
// one would be with the same work; or wait ns, for work a slower machine does on another core.
inline void spin_ns(uint64_t ns)
{
	const uint64_t end = mono_ns() + ns;
	while (mono_ns() < end) {
	}
}

inline void sleep_ns(uint64_t ns)
{
	timespec ts = { (time_t)(ns / 1000000000ull), (long)(ns % 1000000000ull) };
	while (clock_nanosleep(CLOCK_MONOTONIC, 0, &ts, &ts) == EINTR) {	// a signal: sleep the rest
	}
}
