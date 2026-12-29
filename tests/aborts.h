// For a test of what must end the process (common/expect.h).
#pragma once
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>

namespace tests {

// Whether a process that does this is ended by abort. The process is a copy of this one, which says nothing and
// leaves no core. An action that returns or throws did not end it so: the copy ends there, and goes on to no other
// test.
template <class Action> bool aborts(Action &&action)
{
	const pid_t child = fork();
	if (child < 0) {  // nothing was tried: neither answer would be true
		std::perror("fork");
		std::abort();
	}
	if (child == 0) {
		const rlimit no_core{ 0, 0 };
		setrlimit(RLIMIT_CORE, &no_core);
		if (!freopen("/dev/null", "w", stderr))
			_exit(2);
		try {
			action();
		} catch (...) {
			_exit(3);
		}
		_exit(0);
	}
	int status = 0;
	return waitpid(child, &status, 0) == child && WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

}  // namespace tests
