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
// Delays are kept apart for peers under the same access switch and under others (hosts.tsv column 4).
// Prints one JSON line.
//
// usage: latency --hosts <hosts.tsv> --self <id> [--size 4096] [--period-us 10000]
//               [--port 9000] [--start <ns>] [--dur <s>]
#include "common.h"
#include <arpa/inet.h>
#include <poll.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <unistd.h>

#define MAX_NODES 4096
#define MAGIC 0x5357524du		// "SWRM"

struct msg {
	uint32_t magic, src;
	uint64_t seq, mono, real;
};

static struct sockaddr_in addr[MAX_NODES];
static int leaf[MAX_NODES], n_nodes;	// each node's access switch (hosts.tsv column 4)

static void read_hosts(const char *path, int port)
{
	FILE *f = fopen(path, "r");
	char ns[64], ip[64], cpus[256];
	int id, g;

	if (!f)
		die(path);
	while (fscanf(f, "%d %63s %63s %d %255s", &id, ns, ip, &g, cpus) == 5) {
		if (id != n_nodes || id >= MAX_NODES) {
			fprintf(stderr, "latency: %s: ids must run 0, 1, 2, ...\n", path);
			exit(2);
		}
		addr[id].sin_family = AF_INET;
		addr[id].sin_port = htons(port);
		if (inet_pton(AF_INET, ip, &addr[id].sin_addr) != 1)
			die(ip);
		leaf[id] = g;
		n_nodes++;
	}
	fclose(f);
}

struct stats {
	uint64_t recv, bad;
	struct hist kernel[2], app[2];		// [0] same access switch, [1] another
};

static void drain(int fd, int self, struct stats *st, char *buf, size_t size)
{
	for (;;) {
		char ctl[256];
		struct iovec iov = { buf, size };
		struct msghdr mh = { .msg_iov = &iov, .msg_iovlen = 1, .msg_control = ctl, .msg_controllen = sizeof(ctl) };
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
		int far = leaf[m->src] != leaf[self];
		st->recv++;
		hist_add(&st->app[far], (int64_t)(mono - m->mono));
		if (kreal)
			hist_add(&st->kernel[far], (int64_t)(kreal - m->real));
	}
}

// Receive until t (CLOCK_MONOTONIC ns).
static void serve_until(int fd, uint64_t t, int self, struct stats *st, char *buf, size_t size)
{
	struct pollfd p = { .fd = fd, .events = POLLIN };

	for (;;) {
		uint64_t now = mono_ns();

		if (now >= t)
			return;
		struct timespec to = { .tv_sec = (t - now) / 1000000000ull, .tv_nsec = (t - now) % 1000000000ull };
		if (ppoll(&p, 1, &to, NULL) > 0)
			drain(fd, self, st, buf, size);
	}
}

int main(int argc, char **argv)
{
	static const struct option opts[] = {
		{ "hosts", required_argument, 0, 'h' }, { "self", required_argument, 0, 'i' },
		{ "size", required_argument, 0, 'z' }, { "period-us", required_argument, 0, 'p' },
		{ "port", required_argument, 0, 'P' }, TIMING_OPTS, { 0 }
	};
	struct timing t = { .dur = 10000000000ull };
	const char *hosts = NULL;
	long self = -1, size = 4096, period_us = 10000, port = 9000;
	int c;

	while ((c = getopt_long(argc, argv, "", opts, NULL)) != -1) {
		if (timing_opt(&t, c, optarg))
			continue;
		switch (c) {
		case 'h': hosts = optarg; break;
		case 'i': self = strtol(optarg, NULL, 10); break;
		case 'z': size = strtol(optarg, NULL, 10); break;
		case 'p': period_us = strtol(optarg, NULL, 10); break;
		case 'P': port = strtol(optarg, NULL, 10); break;
		default:
			fprintf(stderr, "usage: latency --hosts FILE --self ID [--size B] [--period-us N] [--port N] "
				"[--start NS] [--dur S]\n");
			return 2;
		}
	}
	if (!hosts || self < 0 || size < (long)sizeof(struct msg) || size > 65000 || period_us < 1) {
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
	for (int k = 0; k < 2; k++) {
		hist_init(&st.kernel[k]);
		hist_init(&st.app[k]);
	}
	struct msg *m = (struct msg *)buf;
	uint64_t sent = 0, send_err = 0, slot = period_us * 1000 / (n_nodes - 1);

	timing_wait(&t);
	uint64_t end = t.start + t.dur;
	for (uint64_t r = 0;; r++) {
		uint64_t base = t.start + r * period_us * 1000;

		if (base >= end)
			break;
		for (int k = 0; k < n_nodes - 1; k++) {
			serve_until(fd, base + k * slot, self, &st, buf, 65536);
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
	serve_until(fd, end + 300000000ull, self, &st, buf, 65536);	// let the last messages arrive

	printf("{\"self\": %ld, \"nodes\": %d, \"size\": %ld, \"period_us\": %ld, \"sent\": %llu, "
	       "\"send_err\": %llu, \"recv\": %llu, \"bad\": %llu, \"late_us\": %ld, ",
	       self, n_nodes, size, period_us, (unsigned long long)sent, (unsigned long long)send_err,
	       (unsigned long long)st.recv, (unsigned long long)st.bad, t.late_us);
	hist_json(stdout, "kernel_near", &st.kernel[0]);
	printf(", ");
	hist_json(stdout, "kernel_far", &st.kernel[1]);
	printf(", ");
	hist_json(stdout, "app_near", &st.app[0]);
	printf(", ");
	hist_json(stdout, "app_far", &st.app[1]);
	printf("}\n");
	return 0;
}
