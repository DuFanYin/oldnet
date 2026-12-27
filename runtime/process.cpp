#include "runtime/process.h"

#include <signal.h>
#include <sys/resource.h>

#include <initializer_list>

namespace runtime {

namespace {

sigset_t taken()
{
	sigset_t s;
	sigemptyset(&s);
	for (int sig : { SIGINT, SIGTERM, SIGHUP, SIGUSR1 })
		sigaddset(&s, sig);
	return s;
}

}  // namespace

void process_setup()
{
	signal(SIGPIPE, SIG_IGN);
	const sigset_t s = taken();
	pthread_sigmask(SIG_BLOCK, &s, nullptr);
	rlimit r;
	if (getrlimit(RLIMIT_NOFILE, &r) == 0 && r.rlim_cur < r.rlim_max) {
		r.rlim_cur = r.rlim_max;
		setrlimit(RLIMIT_NOFILE, &r);
	}
}

bool ends_process(int sig) { return sig == SIGINT || sig == SIGTERM || sig == SIGHUP; }

void process_ending()
{
	signal(SIGUSR1, SIG_IGN);
	const sigset_t s = taken();
	pthread_sigmask(SIG_UNBLOCK, &s, nullptr);
}

}  // namespace runtime
