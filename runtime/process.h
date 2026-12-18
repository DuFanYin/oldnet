// What every process of a run (a node, a coordinator) does first, before it starts any thread, and at its end.
#pragma once

namespace runtime {

// SIGPIPE ignored; SIGINT, SIGTERM, SIGHUP and SIGUSR1 blocked, in this thread and every thread it starts, so
// that its loop takes them (Loop::on_signal); as many file descriptors as the hard limit allows (a node of a
// run of 512 has a socket to each peer and one from each, over the usual soft limit of 1024)
void process_setup();

// SIGINT, SIGTERM or SIGHUP: the process asked to end
bool ends_process(int sig);

// once its loop is over: those signals no longer blocked (SIGUSR1 ignored), so that another one ends a process
// whose end hangs
void process_ending();

}	// namespace runtime
