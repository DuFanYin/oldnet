// The process's output: lines on stderr, each after its time in seconds since an origin (the plan's log_t0, one
// for every process of a run on one host; else the process's start), then whose it is. Those a program reads, its
// events and its counts, are of one form (device/line.h: a device::Line's str()); any other is a sentence for a
// person. A line is written whole and at once,
// from whichever thread logs it: none waits in memory, so a process killed (SIGKILL) has written every line
// it logged, the last check that failed too. stderr is a pipe or a socket to the system's logger (experiments.run's
// LogWriter): a file there would hold the thread that logs, the loop's too, while its file system waits (a
// commit, which a log's fdatasync starts, holds every write to it, seconds on a slow or full disk).
#pragma once
#include <cstdint>
#include <string>

namespace runtime {

void log_since(uint64_t t0);  // the origin, a time of the device's clock in ns (device/clock.h: the
			      // run's origin, which it reads as the host's)
void log_line(const std::string &line);
// The process's own lines: after whose it is ("node 3: "), said once as the process starts
void log_owner(std::string whose);
void log_own(const std::string &line);

}  // namespace runtime
