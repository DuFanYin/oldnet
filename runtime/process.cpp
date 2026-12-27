#include "runtime/process.h"

#include <signal.h>

#include <initializer_list>

namespace runtime {

namespace {

sigset_t loop_signals()
{
	sigset_t signals;
	sigemptyset(&signals);
	for (const int signal : { SIGINT, SIGTERM, SIGHUP, SIGUSR1 })
		sigaddset(&signals, signal);
	return signals;
}

}  // namespace

void set_up_signals()
{
	signal(SIGPIPE, SIG_IGN);
	const sigset_t signals = loop_signals();
	pthread_sigmask(SIG_BLOCK, &signals, nullptr);
}

bool is_end_signal(int signal) { return signal == SIGINT || signal == SIGTERM || signal == SIGHUP; }

void release_signals()
{
	signal(SIGUSR1, SIG_IGN);
	const sigset_t signals = loop_signals();
	pthread_sigmask(SIG_UNBLOCK, &signals, nullptr);
}

}  // namespace runtime
