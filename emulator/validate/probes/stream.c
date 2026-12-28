// stream: memory bandwidth one node gets.
//
//   --mode triad  a[i] = b[i] + s * c[i] over three arrays of --mb MB each (STREAM
//                 triad; counted as 24 bytes per element, write-allocate not counted)
//   --mode read   sum one buffer of --mb MB, the way decode streams through weights
//   --on-us A --off-us B (read only): read for A us, sleep B us, again: the bandwidth while
//                 reading ("gbs" counts only the reading time), as a node that computes in
//                 bursts and waits for the network between them
// Keep the arrays well above L3 (32 MB per CCD here). Prints one JSON line.
//
// usage: stream --mode triad|read --mb <MB> [--on-us A --off-us B] [--start <ns>] [--dur <s>]
#include "emulator/measure/probes/common.h"

int main(int argc, char **argv)
{
	static const struct option opts[] = { { "mode", required_argument, 0, 'm' },
		{ "mb", required_argument, 0, 'b' }, { "on-us", required_argument, 0, 'o' },
		{ "off-us", required_argument, 0, 'f' }, TIMING_OPTS, { 0 } };
	struct timing t = { .dur = 5000000000ull };
	const char *mode = NULL;
	double mb = 0, on_us = 0, off_us = 0;
	int c;

	while ((c = getopt_long(argc, argv, "", opts, NULL)) != -1) {
		if (timing_opt(&t, c, optarg))
			continue;
		switch (c) {
		case 'm':
			mode = optarg;
			break;
		case 'b':
			mb = strtod(optarg, NULL);
			break;
		case 'o':
			on_us = strtod(optarg, NULL);
			break;
		case 'f':
			off_us = strtod(optarg, NULL);
			break;
		default:
			fprintf(stderr, "usage: stream --mode triad|read --mb MB [--start NS] [--dur S]\n");
			return 2;
		}
	}
	int triad = mode && !strcmp(mode, "triad");
	if (!mode || (!triad && strcmp(mode, "read")) || mb <= 0 || (on_us > 0 && triad)) {
		fprintf(stderr, "stream: --mode triad or read, and --mb\n");
		return 2;
	}

	size_t n = (size_t)(mb * (1 << 20)) / sizeof(double);
	double *a = aligned_alloc(64, n * sizeof(double));
	double *b = triad ? aligned_alloc(64, n * sizeof(double)) : NULL;
	double *cc = triad ? aligned_alloc(64, n * sizeof(double)) : NULL;
	if (!a || (triad && (!b || !cc)))
		die("alloc");
	for (size_t i = 0; i < n; i++) {
		a[i] = 1.0;
		if (triad) {
			b[i] = 2.0;
			cc[i] = 0.5;
		}
	}

	timing_wait(&t);
	uint64_t end = t.start + t.dur, now;
	double bytes = 0, sink = 0;
	if (on_us > 0) {  // bursts: chunks of 64 KB until on_us is up, then sleep off_us
		const size_t chunk = 65536 / sizeof(double);
		uint64_t active = 0;
		size_t pos = 0;
		do {
			const uint64_t b0 = mono_ns(), stop = b0 + (uint64_t)(on_us * 1000);
			do {
				double s0 = 0, s1 = 0;
				for (size_t i = pos; i + 1 < pos + chunk; i += 2) {
					s0 += a[i];
					s1 += a[i + 1];
				}
				sink += s0 + s1;
				bytes += 8.0 * chunk;
				pos = pos + 2 * chunk > n ? 0 : pos + chunk;
				now = mono_ns();
			} while (now < stop);
			active += now - b0;
			const uint64_t off_ns = (uint64_t)(off_us * 1000);
			struct timespec ts = { (time_t)(off_ns / 1000000000ull), (long)(off_ns % 1000000000ull) };
			while (nanosleep(&ts, &ts) != 0)  // interrupted: sleep the rest
				if (errno != EINTR)
					die("nanosleep");
			now = mono_ns();
		} while (now < end);
		printf("{\"mode\": \"read\", \"mb\": %.1f, \"on_us\": %.0f, \"off_us\": %.0f, \"secs\": %.4f, "
		       "\"active_secs\": %.4f, \"gbs\": %.4f, \"late_us\": %ld, \"sink\": %g}\n",
			mb, on_us, off_us, (now - t.start) / 1e9, active / 1e9, bytes / (active / 1e9) / 1e9, t.late_us,
			sink);
		return 0;
	}
	do {
		if (triad) {
			for (size_t i = 0; i < n; i++)
				a[i] = b[i] + 3.0 * cc[i];
			bytes += 24.0 * n;
		} else {
			double s0 = 0, s1 = 0, s2 = 0, s3 = 0;

			for (size_t i = 0; i + 3 < n; i += 4) {
				s0 += a[i];
				s1 += a[i + 1];
				s2 += a[i + 2];
				s3 += a[i + 3];
			}
			sink += s0 + s1 + s2 + s3;
			bytes += 8.0 * n;
		}
		now = mono_ns();
	} while (now < end);

	double secs = (now - t.start) / 1e9;
	printf("{\"mode\": \"%s\", \"mb\": %.1f, \"secs\": %.4f, \"gbs\": %.4f, \"late_us\": %ld, \"sink\": %g}\n",
		mode, mb, secs, bytes / secs / 1e9, t.late_us, sink + a[n / 2]);
	return 0;
}
