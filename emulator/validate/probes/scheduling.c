// scheduling: how long a node is kept off the CPU.
//
//   --mode hiccup  spin reading the clock; every gap between two reads longer than
//                  --thresh-us is a pause (the node was not running). Reports the
//                  pause histogram and the fraction of time the node ran.
//   --mode wake    sleep to absolute deadlines every --period-us and record how late
//                  each wake-up is: what a node waiting on the network sees when its
//                  message arrives while the node's CPU is busy with other nodes.
// Prints one JSON line.
//
// usage: scheduling --mode hiccup|wake [--thresh-us 20] [--period-us 1000] [--start <ns>] [--dur <s>]
#include "emulator/measure/probes/common.h"
#include <sys/prctl.h>

int main(int argc, char **argv)
{
	static const struct option opts[] = { { "mode", required_argument, 0, 'm' },
		{ "thresh-us", required_argument, 0, 't' }, { "period-us", required_argument, 0, 'p' }, TIMING_OPTS,
		{ 0 } };
	struct timing t = { .dur = 5000000000ull };
	const char *mode = NULL;
	long thresh_us = 20, period_us = 1000;
	int c;

	while ((c = getopt_long(argc, argv, "", opts, NULL)) != -1) {
		if (timing_opt(&t, c, optarg))
			continue;
		switch (c) {
		case 'm':
			mode = optarg;
			break;
		case 't':
			thresh_us = strtol(optarg, NULL, 10);
			break;
		case 'p':
			period_us = strtol(optarg, NULL, 10);
			break;
		default:
			fprintf(stderr,
				"usage: scheduling --mode hiccup|wake [--thresh-us N] [--period-us N] "
				"[--start NS] [--dur S]\n");
			return 2;
		}
	}
	if (!mode || (strcmp(mode, "hiccup") && strcmp(mode, "wake")) || thresh_us < 1 || period_us < 10) {
		fprintf(stderr, "scheduling: --mode hiccup or wake; --thresh-us >= 1, --period-us >= 10\n");
		return 2;
	}

	struct hist h;
	hist_init(&h);
	prctl(PR_SET_TIMERSLACK, 1);  // default 50 us slack would hide the wake-up latency
	timing_wait(&t);
	uint64_t end = t.start + t.dur, now = t.start;

	if (!strcmp(mode, "hiccup")) {
		uint64_t thresh = thresh_us * 1000, prev = mono_ns();

		while ((now = mono_ns()) < end) {
			if (now - prev > thresh)
				hist_add(&h, now - prev);
			prev = now;
		}
		double secs = (now - t.start) / 1e9;
		printf("{\"mode\": \"hiccup\", \"secs\": %.4f, \"ran\": %.5f, \"late_us\": %ld, ", secs,
			1 - h.sum_ns / 1e9 / secs, t.late_us);
	} else {
		uint64_t next = t.start;

		for (;;) {
			next += period_us * 1000;
			if (next >= end)
				break;
			sleep_until(next);
			now = mono_ns();
			hist_add(&h, now - next);
		}
		printf("{\"mode\": \"wake\", \"period_us\": %ld, \"late_us\": %ld, ", period_us, t.late_us);
	}
	hist_json(stdout, "hist", &h);
	printf("}\n");
	return 0;
}
