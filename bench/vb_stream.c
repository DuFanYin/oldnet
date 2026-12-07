// vb_stream: memory bandwidth one node gets.
//
//   --mode triad  a[i] = b[i] + s * c[i] over three arrays of --mb MB each (STREAM
//                 triad; counted as 24 bytes per element, write-allocate not counted)
//   --mode read   sum one buffer of --mb MB, the way decode streams through weights
// Keep the arrays well above L3 (32 MB per CCD here). Prints one JSON line.
//
// usage: vb_stream --mode triad|read --mb <MB> [--start <ns>] [--dur <s>]
#include "common.h"

int main(int argc, char **argv)
{
	static const struct option opts[] = {
		{ "mode", required_argument, 0, 'm' }, { "mb", required_argument, 0, 'b' }, TIMING_OPTS, { 0 }
	};
	struct timing t = { .dur = 5000000000ull };
	const char *mode = NULL;
	double mb = 0;
	int c;

	while ((c = getopt_long(argc, argv, "", opts, NULL)) != -1) {
		if (timing_opt(&t, c, optarg))
			continue;
		switch (c) {
		case 'm': mode = optarg; break;
		case 'b': mb = strtod(optarg, NULL); break;
		default: fprintf(stderr, "usage: vb_stream --mode triad|read --mb MB [--start NS] [--dur S]\n"); return 2;
		}
	}
	int triad = mode && !strcmp(mode, "triad");
	if (!mode || (!triad && strcmp(mode, "read")) || mb <= 0) {
		fprintf(stderr, "vb_stream: --mode triad or read, and --mb\n");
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
