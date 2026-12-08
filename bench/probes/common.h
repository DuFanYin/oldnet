// Shared pieces of the probes (programs bench/ runs inside nodes): clocks, a common start time,
// option parsing and a 1 us histogram printed as JSON.
//
// Every node of an emulated swarm runs on the same host kernel, so their
// CLOCK_MONOTONIC readings can be compared directly: the driver hands every
// node the same absolute start time and they all begin together.
#ifndef SWARM_BENCH_COMMON_H
#define SWARM_BENCH_COMMON_H
#define _GNU_SOURCE
#include <errno.h>
#include <getopt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t clock_ns(clockid_t c)
{
	struct timespec ts;

	clock_gettime(c, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

static inline uint64_t mono_ns(void)
{
	return clock_ns(CLOCK_MONOTONIC);
}

static inline void sleep_until(uint64_t t)
{
	struct timespec ts = { .tv_sec = t / 1000000000ull, .tv_nsec = t % 1000000000ull };

	while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL) == EINTR)
		;
}

static inline void die(const char *what)
{
	fprintf(stderr, "%s: %s\n", what, errno ? strerror(errno) : "failed");
	exit(1);
}

// --start and --dur, common to every benchmark. Start 0 means "now".
struct timing {
	uint64_t start;		// CLOCK_MONOTONIC ns
	uint64_t dur;		// ns
	long late_us;		// how far past start we were when ready (0 if on time)
};

static inline void timing_wait(struct timing *t)
{
	uint64_t now = mono_ns();

	if (!t->start)
		t->start = now;
	t->late_us = now > t->start ? (long)((now - t->start) / 1000) : 0;
	sleep_until(t->start);
}

// Histogram with 1 us buckets up to HIST_US, larger values in "over" (max still exact).
#define HIST_US 200000
struct hist {
	uint64_t *b;
	uint64_t count, over, max_ns, sum_ns;
};

static inline void hist_init(struct hist *h)
{
	memset(h, 0, sizeof(*h));
	h->b = calloc(HIST_US, sizeof(*h->b));
	if (!h->b)
		die("calloc");
}

static inline void hist_add(struct hist *h, int64_t ns)
{
	if (ns < 0)
		ns = 0;
	uint64_t us = (uint64_t)ns / 1000;

	if (us < HIST_US)
		h->b[us]++;
	else
		h->over++;
	h->count++;
	h->sum_ns += ns;
	if ((uint64_t)ns > h->max_ns)
		h->max_ns = ns;
}

// "name": {"count": n, "sum_us": s, "max_us": m, "over": o, "b": [[us, count], ...]}
static inline void hist_json(FILE *f, const char *name, const struct hist *h)
{
	int first = 1;

	fprintf(f, "\"%s\": {\"count\": %llu, \"sum_us\": %.1f, \"max_us\": %.1f, \"over\": %llu, \"b\": [",
		name, (unsigned long long)h->count, h->sum_ns / 1e3, h->max_ns / 1e3,
		(unsigned long long)h->over);
	for (int i = 0; i < HIST_US; i++) {
		if (!h->b[i])
			continue;
		fprintf(f, "%s[%d, %llu]", first ? "" : ", ", i, (unsigned long long)h->b[i]);
		first = 0;
	}
	fprintf(f, "]}");
}

// Option table helpers: every benchmark accepts --start <ns> and --dur <seconds>.
#define TIMING_OPTS { "start", required_argument, 0, 'S' }, { "dur", required_argument, 0, 'D' }

static inline int timing_opt(struct timing *t, int c, const char *arg)
{
	switch (c) {
	case 'S': t->start = strtoull(arg, NULL, 10); return 1;
	case 'D': t->dur = (uint64_t)(strtod(arg, NULL) * 1e9); return 1;
	}
	return 0;
}

#endif
