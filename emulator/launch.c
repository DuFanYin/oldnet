// launch: start a program inside an emulated node.
//   joins the node's network namespace (/run/netns/<ns>), moves itself into the
//   node's cgroup and its resctrl group (memory bandwidth and L3 limits),
//   optionally sets its scheduler slice, then execs the program. In a cgroup it is also the first the kernel
//   kills when the container, not the cgroup, is out of memory (oom_score_adj 1000): what the emulator starts
//   goes before anything else that runs in the container.
//   Children inherit all of them.
// usage: launch [-n <netns>] [-c <cgroup dir>] [-r <resctrl group dir>] [-s <slice in us>] -- <program> [args...]
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

// struct sched_attr, as in include/uapi/linux/sched/types.h (SCHED_ATTR_SIZE_VER1)
struct sched_attr_v1 {
	uint32_t size;
	uint32_t sched_policy;
	uint64_t sched_flags;
	int32_t sched_nice;
	uint32_t sched_priority;
	uint64_t sched_runtime;  // for SCHED_OTHER: the slice, in ns (EEVDF custom slice)
	uint64_t sched_deadline;
	uint64_t sched_period;
	uint32_t sched_util_min;
	uint32_t sched_util_max;
};

static void die(const char *what)
{
	fprintf(stderr, "launch: %s: %s\n", what, strerror(errno));
	exit(127);
}

int main(int argc, char **argv)
{
	const char *ns = NULL, *cg = NULL, *rg = NULL;
	long slice_us = 0;
	int opt;

	while ((opt = getopt(argc, argv, "+n:c:r:s:")) != -1) {
		switch (opt) {
		case 'n':
			ns = optarg;
			break;
		case 'c':
			cg = optarg;
			break;
		case 'r':
			rg = optarg;
			break;
		case 's':
			slice_us = strtol(optarg, NULL, 10);
			break;
		default:
			fprintf(stderr,
				"usage: %s [-n netns] [-c cgroup] [-r resctrl group] [-s slice_us] -- prog [args]\n",
				argv[0]);
			return 127;
		}
	}
	if (optind >= argc) {
		fprintf(stderr, "launch: no program given\n");
		return 127;
	}

	if (cg) {
		char path[4096];
		int fd;

		snprintf(path, sizeof(path), "%s/cgroup.procs", cg);
		fd = open(path, O_WRONLY);
		if (fd < 0 || write(fd, "0\n", 2) != 2)  // "0" moves the writing process
			die(path);
		close(fd);
		fd = open("/proc/self/oom_score_adj", O_WRONLY);
		if (fd < 0 || write(fd, "1000\n", 5) != 5)
			die("/proc/self/oom_score_adj");
		close(fd);
	}
	if (ns) {
		char path[4096];
		int fd;

		snprintf(path, sizeof(path), "/run/netns/%s", ns);
		fd = open(path, O_RDONLY | O_CLOEXEC);
		if (fd < 0)
			die(path);
		if (setns(fd, CLONE_NEWNET) < 0)
			die("setns");
		close(fd);
	}
	if (rg) {
		char path[4096], pid[32];
		int fd, n = snprintf(pid, sizeof(pid), "%d\n", (int)getpid());

		snprintf(path, sizeof(path), "%s/tasks", rg);  // resctrl takes a pid, not "0"
		fd = open(path, O_WRONLY);
		if (fd < 0 || write(fd, pid, n) != n)
			die(path);
		close(fd);
	}
	if (slice_us > 0) {
		struct sched_attr_v1 attr = {
			.size = sizeof(attr),
			.sched_policy = SCHED_OTHER,
			.sched_runtime = (uint64_t)slice_us * 1000,
		};

		if (syscall(SYS_sched_setattr, 0, &attr, 0) < 0)
			die("sched_setattr (slice)");
	}
	execvp(argv[optind], &argv[optind]);
	die(argv[optind]);
}
