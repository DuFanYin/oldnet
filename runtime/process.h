// How a process of a run, a node's or a requester's, takes its signals.
#pragma once

namespace runtime {

// Called first of all, before the process starts a thread. SIGPIPE is ignored: whoever reads the process's log may end
// first. SIGINT, SIGTERM, SIGHUP and SIGUSR1 are blocked in every thread, and come to the loop (Loop::on_signal).
void set_up_signals();

// Whether the signal asks the process to end: SIGINT, SIGTERM or SIGHUP.
bool is_end_signal(int signal);

// Called once the loop is over. Those signals are blocked no more, so that another one kills a process whose end hangs.
// SIGUSR1 is ignored.
void release_signals();

}  // namespace runtime
