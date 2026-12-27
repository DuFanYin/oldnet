// burn: keeps one hardware thread busy at the lowest priority, so that its core neither clocks down nor
// sleeps while the nodes on it sleep through their padding (runtime/emulated/compute_device.h). Started by `up` with
// [emulation] burn through launch -c, already in a cgroup of its own with cpu.idle 1 beside the nodes' (cgroup.py): any
// node takes the thread from it at once, and it gets no share against them. It sets SCHED_IDLE and its CPU itself, and
// ends rather than spin without them. Even PAUSE slows the core's other thread (a node there took 11.4 ms of CPU
// against 7.8 alone): put nodes on one thread of a core, and leave the other free. usage: burn [cpu]
#define _GNU_SOURCE
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
	struct sched_param param = { 0 };

	if (argc > 1) {
		cpu_set_t set;

		CPU_ZERO(&set);
		CPU_SET(atoi(argv[1]), &set);
		if (sched_setaffinity(0, sizeof(set), &set) < 0) {
			perror("burn: sched_setaffinity");
			return 1;
		}
	}
	if (sched_setscheduler(0, SCHED_IDLE, &param) < 0) {
		perror("burn: sched_setscheduler");
		return 1;
	}
	for (;;)
		__builtin_ia32_pause();
}
