// The process's log: lines on stderr, each after its time in seconds since an origin (the plan's log_t0, one
// for every process of a run on one host; else the process's start). A line is written whole and at once,
// from whichever thread logs it: none waits in memory, so a process killed (SIGKILL) has written every line
// it logged, the last WRONG too. stderr is a pipe or a socket to the system's logger (experiments.run's
// LogWriter): a file there would hold the thread that logs, the loop's too, while its file system waits (a
// commit, which a checkpoint's fdatasync starts, holds every write to it, seconds on a slow or full disk).
#pragma once
#include <cstdint>
#include <string>

void log_since(uint64_t t0);		// the origin, a CLOCK_MONOTONIC time in ns
void log_line(const std::string &line);
