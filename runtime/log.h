// The process's log: lines on stderr, each after its time in seconds since an origin (the plan's log_t0, one
// for every process of a run on one host; else the process's start). A line is written whole and at once,
// from whichever thread logs it: none waits in memory, so a process killed (SIGKILL) has written every line
// it logged, the last WRONG too. stderr is a pipe or a socket to the system's logger (experiments.run's
// LogWriter): a file there would hold the thread that logs, the loop's too, while its file system waits (a
// commit, which a checkpoint's fdatasync starts, holds every write to it, seconds on a slow or full disk).
#pragma once
#include <cstdint>
#include <string>

namespace runtime {

void log_since(uint64_t t0);		// the origin, a time of the device's clock in ns (device/clock.h: the
					// run's origin, which it reads as the host's)
void log_line(const std::string &line);
// The process's own lines (the protocol's say whose they are themselves): after whose it is ("node 3: "), said once as
// the process starts
void log_owner(std::string whose);
void log_own(const std::string &line);

// A counts line: "counts", its kind, then name=value for each count, in the order given, each a whole number.
// A struct's counts are named once, where it is defined: its each() gives every one with its name (its X macro:
// NODE_COUNTS, ENDPOINT_COUNTS, STEP_COUNTS, GRAPH_STATS); a prefix tells apart two of one kind. experiments.run
// reads the last line of each kind a node wrote, whatever its names.
struct CountsLine {
	std::string s;
	explicit CountsLine(const char *kind) : s(std::string("counts ") + kind) {}
	void put(const std::string &name, uint64_t v) { s += ' ' + name + '=' + std::to_string(v); }
	template <class C> void add(const C &c, const char *prefix = "")
	{
		c.each([&](const char *name, uint64_t v) { put(prefix + std::string(name), v); });
	}
};

}	// namespace runtime
