// The process's log: lines on stderr, each after its time in seconds and whose it is (common/line.h).
//
// The thread that logs a line writes it at once, so a process that is killed has written every line that it logged.
// stderr is to be a pipe or a socket: a file would hold that thread, the loop's too, while its file system waits.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace runtime {

// The time (device_ns) that the lines' times count from, one for every process of a run. Until it is set, the process's
// start.
void set_log_origin(uint64_t t);
// What stands before each line: "node 3: ".
void set_log_owner(std::string owner);
void log_own(const std::string &line);
// Several lines with one time, and none of another thread's between them.
void log_own_at_once(const std::vector<std::string> &lines);

}  // namespace runtime
