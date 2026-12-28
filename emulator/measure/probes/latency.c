// latency: every node sends a small UDP message to every other node, round after round,
// and measures one-way delays with the host's shared clocks.
//
// Schedule: each round of --period-us has N-1 slots; in slot k node i sends to node
// (i + 1 + k) mod N. In every slot each node sends one message and receives one, so
// there is no queueing at a sender and no incast at a receiver: the delays measure
// the emulated links and the host, not traffic jams. Each message carries its send
// time on CLOCK_MONOTONIC and CLOCK_REALTIME. The receiver records
//   kernel: kernel receive timestamp (SO_TIMESTAMPNS, realtime) - send realtime
//   app:    monotonic time when recvmsg returned           - send monotonic
// so app - kernel is how long the receiving node waited for the CPU.
// After its last message it goes on receiving for --linger-us (the others' last are on their way), and prints one
// JSON line. With --series-ms it also prints a line each so many ms of what came since the last: the mark on
// CLOCK_MONOTONIC (ns), the messages, the mean and the greatest of kernel (us), the mean and the greatest of
// app - kernel (us).
//
// usage: latency --hosts <hosts.tsv> --self <id> [--size 4096] [--period-us 10000]
//               [--port 9000] [--start <ns>] [--dur <s>] [--linger-us 300000] [--series-ms 0]
#include "common.h"
#include <arpa/inet.h>
#include <poll.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <unistd.h>

#define MAX_NODES 4096
#define MAGIC 0x4f4c444eu  // "OLDN"

struct msg {
	uint32_t magic, src;
	uint64_t seq, mono, real;
};

static struct sockaddr_in addr[MAX_NODES];
static int n_nodes;

static void read_hosts(const char *path, int port)
{
	FILE *f = fopen(path, "r");
	char ns[64], ip[64], cpus[256];
	int id;

	if (!f)
		die(path);
	while (fscanf(f, "%d %63s %63s %255s", &id, ns, ip, cpus) == 4) {
		if (id != n_nodes || id >= MAX_NODES) {
			fprintf(stderr, "latency: %s: ids must run 0, 1, 2, ...\n", path);
			exit(2);
		}
		addr[id].sin_family = AF_INET;
		addr[id].sin_port = htons(port);
		if (inet_pton(AF_INET, ip, &addr[id].sin_addr) != 1)
			die(ip);
		n_nodes++;
	}
	fclose(f);
}

struct stats {
	uint64_t recv, bad;
	struct hist kernel, app;
	uint64_t every, next, n;             // --series-ms (ns; 0: none), the next mark, what came since the last
	int64_t k_sum, k_max, w_sum, w_max;  // of those: kernel, and app - kernel (the wait for the CPU), ns
};

// the series' lines for the marks that are past
static void series(struct stats *st, uint64_t now)
{
	while (st->every && now >= st->next) {
		printf("%llu %llu %.1f %.1f %.1f %.1f\n", (unsigned long long)st->next, (unsigned long long)st->n,
			st->n ? st->k_sum / 1e3 / st->n : 0.0, st->n ? st->k_max / 1e3 : 0.0,
			st->n ? st->w_sum / 1e3 / st->n : 0.0, st->n ? st->w_max / 1e3 : 0.0);
		st->n = 0;
		st->k_sum = st->w_sum = 0;
		st->k_max = st->w_max = INT64_MIN;
		st->next += st->every;
	}
}

static void drain(int fd, struct stats *st, char *buf, size_t size)
{
	for (;;) {
		char ctl[256];
		struct iovec iov = { buf, size };
		struct msghdr mh = {
			.msg_iov = &iov, .msg_iovlen = 1, .msg_control = ctl, .msg_controllen = sizeof(ctl)
		};
		ssize_t r = recvmsg(fd, &mh, MSG_DONTWAIT);
		uint64_t mono = mono_ns();

		if (r < 0) {
			if (errno == EAGAIN || errno == EINTR)
				return;
			die("recvmsg");
		}
		struct msg *m = (struct msg *)buf;
		if (r < (ssize_t)sizeof(*m) || m->magic != MAGIC || m->src >= (uint32_t)n_nodes) {
			st->bad++;
			continue;
		}
		uint64_t kreal = 0;
		for (struct cmsghdr *cm = CMSG_FIRSTHDR(&mh); cm; cm = CMSG_NXTHDR(&mh, cm)) {
			if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_TIMESTAMPNS) {
				struct timespec ts;

				memcpy(&ts, CMSG_DATA(cm), sizeof(ts));
				kreal = (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
			}
		}
		st->recv++;
		hist_add(&st->app, (int64_t)(mono - m->mono));
		if (kreal)
			hist_add(&st->kernel, (int64_t)(kreal - m->real));
		if (kreal && st->every) {
			int64_t k = (int64_t)(kreal - m->real), w = (int64_t)(mono - m->mono) - k;

			st->n++;
			st->k_sum += k;
			st->w_sum += w;
			if (k > st->k_max)
				st->k_max = k;
			if (w > st->w_max)
				st->w_max = w;
		}
	}
}

// Receive until t (CLOCK_MONOTONIC ns).
static void serve_until(int fd, uint64_t t, struct stats *st, char *buf, size_t size)
{
	struct pollfd p = { .fd = fd, .events = POLLIN };

	for (;;) {
		uint64_t now = mono_ns();

		series(st, now);
		if (now >= t)
			return;
		uint64_t till = st->every && st->next < t ? st->next : t;
		struct timespec to = { .tv_sec = (till - now) / 1000000000ull,
			.tv_nsec = (till - now) % 1000000000ull };
		if (ppoll(&p, 1, &to, NULL) > 0)
			drain(fd, st, buf, size);
	}
}

int main(int argc, char **argv)
{
	static const struct option opts[] = { { "hosts", required_argument, 0, 'h' },
		{ "self", required_argument, 0, 'i' }, { "size", required_argument, 0, 'z' },
		{ "period-us", required_argument, 0, 'p' }, { "port", required_argument, 0, 'P' },
		{ "linger-us", required_argument, 0, 'l' }, { "series-ms", required_argument, 0, 's' }, TIMING_OPTS,
		{ 0 } };
	struct timing t = { .dur = 10000000000ull };
	const char *hosts = NULL;
	long self = -1, size = 4096, period_us = 10000, port = 9000, linger_us = 300000, series_ms = 0;
	int c;

	while ((c = getopt_long(argc, argv, "", opts, NULL)) != -1) {
		if (timing_opt(&t, c, optarg))
			continue;
		switch (c) {
		case 'h':
			hosts = optarg;
			break;
		case 'i':
			self = strtol(optarg, NULL, 10);
			break;
		case 'z':
			size = strtol(optarg, NULL, 10);
			break;
		case 'p':
			period_us = strtol(optarg, NULL, 10);
			break;
		case 'P':
			port = strtol(optarg, NULL, 10);
			break;
		case 'l':
			linger_us = strtol(optarg, NULL, 10);
			break;
		case 's':
			series_ms = strtol(optarg, NULL, 10);
			break;
		default:
			fprintf(stderr,
				"usage: latency --hosts FILE --self ID [--size B] [--period-us N] [--port N] "
				"[--start NS] [--dur S] [--linger-us N] [--series-ms N]\n");
			return 2;
		}
	}
	if (!hosts || self < 0 || size < (long)sizeof(struct msg) || size > 65000 || period_us < 1 || linger_us < 0 ||
		series_ms < 0) {
		fprintf(stderr, "latency: need --hosts and --self; --size from %zu to 65000\n", sizeof(struct msg));
		return 2;
	}
	read_hosts(hosts, port);
	if (self >= n_nodes || n_nodes < 2) {
		fprintf(stderr, "latency: --self %ld but %d nodes in %s\n", self, n_nodes, hosts);
		return 2;
	}

	int fd = socket(AF_INET, SOCK_DGRAM, 0), on = 1, rbuf = 16 << 20, sbuf = 4 << 20;
	if (fd < 0)
		die("socket");
	if (setsockopt(fd, SOL_SOCKET, SO_RCVBUFFORCE, &rbuf, sizeof(rbuf)) ||
		setsockopt(fd, SOL_SOCKET, SO_SNDBUFFORCE, &sbuf, sizeof(sbuf)) ||
		setsockopt(fd, SOL_SOCKET, SO_TIMESTAMPNS, &on, sizeof(on)))
		die("setsockopt");
	if (bind(fd, (struct sockaddr *)&addr[self], sizeof(addr[self])))
		die("bind");
	prctl(PR_SET_TIMERSLACK, 1);

	char *buf = calloc(1, 65536);
	struct stats st = { 0 };
	hist_init(&st.kernel);
	hist_init(&st.app);
	struct msg *m = (struct msg *)buf;
	uint64_t sent = 0, send_err = 0, slot = period_us * 1000 / (n_nodes - 1);

	timing_wait(&t);
	if (series_ms) {
		st.every = series_ms * 1000000ull;
		st.next = t.start + st.every;
		st.k_max = st.w_max = INT64_MIN;
		setvbuf(stdout, NULL, _IOLBF, 0);
	}
	uint64_t end = t.start + t.dur;
	for (uint64_t r = 0;; r++) {
		uint64_t base = t.start + r * period_us * 1000;

		if (base >= end)
			break;
		for (int k = 0; k < n_nodes - 1; k++) {
			serve_until(fd, base + k * slot, &st, buf, 65536);
			int dst = (self + 1 + k) % n_nodes;
			m->magic = MAGIC;
			m->src = self;
			m->seq = sent;
			m->real = clock_ns(CLOCK_REALTIME);
			m->mono = mono_ns();
			if (sendto(fd, buf, size, 0, (struct sockaddr *)&addr[dst], sizeof(addr[dst])) == size)
				sent++;
			else
				send_err++;
		}
	}
	// the others' last messages: a round begun before the end goes on past it, so from now, not from the end
	serve_until(fd, mono_ns() + linger_us * 1000ull, &st, buf, 65536);

	printf("{\"self\": %ld, \"nodes\": %d, \"size\": %ld, \"period_us\": %ld, \"sent\": %llu, "
	       "\"send_err\": %llu, \"recv\": %llu, \"bad\": %llu, \"late_us\": %ld, ",
		self, n_nodes, size, period_us, (unsigned long long)sent, (unsigned long long)send_err,
		(unsigned long long)st.recv, (unsigned long long)st.bad, t.late_us);
	hist_json(stdout, "kernel", &st.kernel);
	printf(", ");
	hist_json(stdout, "app", &st.app);
	printf("}\n");
	return 0;
}
