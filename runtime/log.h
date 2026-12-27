// The process's log: lines on stderr, each after its time in seconds and whose it is. The lines that a program reads,
// the process's events and its counts, are of one form (common/line.h). Any other is a sentence for a person.
//
// A line is written whole and at once, by the thread that logs it. None waits in memory: so a process that is killed
// has written every line it logged, the one that says why not least. stderr is to be a pipe or a socket to whoever
// keeps the log (experiments.run's LogWriter). A file would hold the thread that logs, the loop's too, while its file
// system waits: a commit, which an fdatasync of the storage starts, holds every write to it for seconds on a slow or
// full disk.
#pragma once
#include <cstdint>
#include <string>

namespace runtime {

// The time that the lines' times count from (device_ns): one for every process of a run, the plan's log_t0. Until it is
// set, the process's start.
void set_log_origin(uint64_t t);
// Whose the lines are, as it stands before each: "node 3: ".
void set_log_owner(std::string owner);
void log_own(const std::string &line);

}  // namespace runtime
