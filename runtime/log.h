// The process's log: lines on stderr, each after its time in seconds since an origin (the plan's log_t0, one
// for every process of a run on one host; else the process's start). A line is written whole and at once,
// from whichever thread logs it: none waits in memory, so a process killed (SIGKILL) has written every line
// it logged, the last WRONG too.
#pragma once
#include <cstdint>
#include <string>

void log_since(uint64_t t0);		// the origin, a CLOCK_MONOTONIC time in ns
void log_line(const std::string &line);
