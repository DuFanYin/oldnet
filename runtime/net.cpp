#include "runtime/net.h"

#include <fcntl.h>
#include <poll.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "base/util.h"
#include "protocol/pieces.h"
#include "runtime/fetch.h"

static bool addr_of(const std::string &ip, int port, sockaddr_in &a)
{
	a = {};
	a.sin_family = AF_INET;
	a.sin_port = htons(port);
	return inet_pton(AF_INET, ip.c_str(), &a.sin_addr) == 1;
}

static sockaddr_in must_addr(const std::string &ip, int port)
{
	sockaddr_in a;
	if (!addr_of(ip, port, a))
		die("bad address %s", ip.c_str());
	return a;
}

// small messages must not wait for Nagle; a peer that acknowledges nothing for TCP_TIMEOUT_MS closes the
// connection (also through keepalives when nothing is being sent)
void tune(int fd)
{
	int one = 1, buf = TCP_BUF, tmo = TCP_TIMEOUT_MS, idle = 5, intvl = 2, cnt = 10;
	setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
	if (setsockopt(fd, SOL_SOCKET, SO_SNDBUFFORCE, &buf, sizeof(buf)) != 0)	// root; else best effort
		setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
	if (setsockopt(fd, SOL_SOCKET, SO_RCVBUFFORCE, &buf, sizeof(buf)) != 0)
		setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
	setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &tmo, sizeof(tmo));
	setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
	setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
	setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
	setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
}

int listen_on(const std::string &ip, int port)
{
	int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
	int one = 1;
	setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	sockaddr_in a = must_addr(ip, port);
	if (fd < 0 || bind(fd, (sockaddr *)&a, sizeof(a)) != 0 || listen(fd, SOMAXCONN) != 0)
		die("cannot listen on %s:%d: %s", ip.c_str(), port, strerror(errno));
	return fd;
}

int accept_one(int lfd)
{
	pollfd p = { lfd, POLLIN, 0 };
	if (poll(&p, 1, -1) != 1)
		return -1;
	int fd = accept4(lfd, nullptr, nullptr, SOCK_CLOEXEC);
	if (fd >= 0)
		tune(fd);
	return fd;
}

int connect_begin(const std::string &ip, int port, int &err)
{
	sockaddr_in a;
	if (!addr_of(ip, port, a))
		return -1;
	const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
	if (fd < 0)
		return -1;
	tune(fd);
	err = connect(fd, (sockaddr *)&a, sizeof(a)) == 0 ? 0 : errno;
	return fd;
}

int connect_error(int fd)
{
	int err = 0;
	socklen_t len = sizeof(err);
	if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) != 0)
		return errno;
	return err;
}

int connect_once(const std::string &ip, int port, int ms, const std::function<bool()> &give_up)
{
	int err = 0;
	const int fd = connect_begin(ip, port, err);
	if (fd < 0)
		return -1;
	for (int waited = 0; err == EINPROGRESS;) {
		pollfd q = { fd, POLLOUT, 0 };
		const int r = poll(&q, 1, GIVE_UP_MS);
		if (r > 0)
			err = connect_error(fd);
		else if (r < 0 && errno != EINTR)
			err = errno;
		else if ((waited += r == 0 ? GIVE_UP_MS : 0) >= ms || give_up())
			err = ETIMEDOUT;
	}
	if (err) {
		close(fd);
		return -1;
	}
	fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) & ~O_NONBLOCK);
	return fd;
}

bool send_all(int fd, const void *p, size_t n)
{
	const char *c = (const char *)p;
	while (n) {
		const ssize_t w = send(fd, c, n, MSG_NOSIGNAL);
		if (w < 0 && errno == EINTR)
			continue;
		if (w <= 0)
			return false;
		c += w;
		n -= (size_t)w;
	}
	return true;
}

bool recv_all(int fd, void *p, size_t n, int ms, const std::function<bool()> &give_up)
{
	char *c = (char *)p;
	while (n) {
		pollfd q = { fd, POLLIN, 0 };
		int waited = 0, r0;
		while ((r0 = poll(&q, 1, std::min(GIVE_UP_MS, ms - waited))) == 0 || (r0 < 0 && errno == EINTR)) {
			waited += r0 == 0 ? std::min(GIVE_UP_MS, ms - waited) : 0;
			if (waited >= ms || give_up())
				return false;
		}
		if (r0 < 0)
			return false;
		const ssize_t r = recv(fd, c, n, 0);
		if (r < 0 && errno == EINTR)
			continue;
		if (r <= 0)
			return false;
		c += r;
		n -= (size_t)r;
	}
	return true;
}

int connect_to(const std::string &ip, int port, int timeout_ms, const std::function<bool()> &give_up)
{
	sockaddr_in a;
	if (!addr_of(ip, port, a))
		return -1;
	const uint64_t end = now_ns() + (uint64_t)timeout_ms * 1000000;
	constexpr int ASK_MS = 200;	// give_up() asked at least this often
	auto given_up = [&] { return give_up && give_up(); };
	for (;;) {
		// non-blocking, waited for no longer than what is left: a peer whose packets are dropped
		// would hold a blocking connect for the kernel's SYN timeout, minutes
		int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
		if (fd < 0)
			return -1;
		tune(fd);
		int r = connect(fd, (sockaddr *)&a, sizeof(a));
		if (r != 0 && errno == EINPROGRESS) {
			int err = ETIMEDOUT;
			for (;;) {
				const uint64_t now = now_ns();
				const int left = now < end ? (int)((end - now) / 1000000) + 1 : 1;
				pollfd p = { fd, POLLOUT, 0 };
				const int n = poll(&p, 1, give_up ? std::min(left, ASK_MS) : left);
				if (n == 1) {
					socklen_t len = sizeof(err);
					getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len);
					break;
				}
				if ((n < 0 && errno != EINTR) || now_ns() >= end || given_up())
					break;
			}
			r = err ? -1 : 0;
		}
		if (r == 0) {
			fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) & ~O_NONBLOCK);
			return fd;
		}
		close(fd);
		if (now_ns() > end || given_up())
			return -1;
		usleep((useconds_t)(CONNECT_RETRY_S * 1e6));
	}
}

// ---------------------------------------------------------------- datagrams

UdpBufs udp_bufs(const Layout &lay, const Link &link, const Settings &set, uint64_t sum_token, uint64_t hand_token,
		 uint64_t head_token)
{
	const size_t C = (size_t)std::max(set.chunk_len, 1), D = (size_t)std::max(link.datagram_max, 1);
	const int64_t hand = hand_token ? (int64_t)pieces_in(C * hand_token, D) : 0,
		      sum = sum_token && lay.P > 1 ? (int64_t)pieces_in(C * sum_token, D) : 0,
		      per_shard = (lay.N + lay.S - 1) / std::max(lay.S, 1);	// the nodes of a shard
	// the head's: the most shards a partner gives the best of (rank 0's stages: G - 1 over P, rounded up, of P
	// shards each); on the last stage's multicast socket the others' partial sums, of 8 bytes for each of its
	// rows' best and its stages' shards', on another stage's the head's input
	const int64_t served = (int64_t)lay.head_served(lay.shard(lay.G - 1, 0)).size(),
		      head = std::max<int64_t>((lay.P - 1) * (int64_t)pieces_in(8 * (size_t)(1 + served), D),
					       head_token ? (int64_t)pieces_in(head_token, D) : 0);
	UdpBufs b;
	b.in = (hand + served + SMALL_DATAGRAMS) * DATAGRAM_CHARGE;
	b.out = (per_shard * hand + sum + SMALL_DATAGRAMS) * DATAGRAM_CHARGE;
	b.multicast = lay.S > 1 ? ((lay.P - 1) * sum + head + SMALL_DATAGRAMS) * DATAGRAM_CHARGE : 0;
	return b;
}

// what one buffer asks of the device's limit (the kernel doubles it): "" if it fits, else why not
static std::string buf_over(const char *what, int64_t asked, int64_t limit, const char *name)
{
	if (limit <= 0 || asked <= limit)
		return "";
	return strf("%s asks %lld bytes, more than the device's net.core.%s, %lld (the plan's socket_max)", what,
		    (long long)asked, name, (long long)limit);
}

std::string bufs_over(const UdpBufs &b)
{
	const SocketMax &m = b.max;
	for (const std::string &why : { buf_over("a UDP socket's receive buffer", std::max(b.in, b.multicast) / 2, m.rmem, "rmem_max"),
					 buf_over("a UDP socket's send buffer", b.out / 2, m.wmem, "wmem_max"),
					 buf_over("a TCP connection's receive buffer", TCP_BUF, m.rmem, "rmem_max"),
					 buf_over("a TCP connection's send buffer", TCP_BUF, m.wmem, "wmem_max"),
					 buf_over("a fetch's receive buffer", FETCH_BUF, m.rmem, "rmem_max"),
					 buf_over("a fetch's send buffer", FETCH_BUF, m.wmem, "wmem_max") })
		if (!why.empty())
			return why;
	return "";
}

// a socket's buffer: half the bytes (the kernel doubles it), forced where the process may (CAP_NET_ADMIN), but
// never beyond the device's limit (0: not said). "" if the kernel gives it, else why not: it caps the size at the
// host's limit unless it may be forced
static std::string udp_buf(int fd, int force, int opt, int64_t bytes, int64_t device_max)
{
	const int half = (int)std::min<int64_t>(bytes / 2, INT32_MAX);
	const char *limit = opt == SO_RCVBUF ? "rmem_max" : "wmem_max";
	if (const std::string why = buf_over(opt == SO_RCVBUF ? "a UDP socket's receive buffer" : "a UDP socket's send buffer",
					     half, device_max, limit); !why.empty())
		return why;	// the plan's budget is refused before this (runtime/budget.h)
	if (setsockopt(fd, SOL_SOCKET, force, &half, sizeof(half)) != 0)
		setsockopt(fd, SOL_SOCKET, opt, &half, sizeof(half));
	int got = 0;
	socklen_t n = sizeof(got);
	if (getsockopt(fd, SOL_SOCKET, opt, &got, &n) != 0)
		return strf("cannot read a UDP socket's buffer: %s", strerror(errno));
	if ((int64_t)got >= 2 * (int64_t)half)
		return "";
	std::string max = "?";
	if (FILE *f = fopen(strf("/proc/sys/net/core/%s", limit).c_str(), "r")) {
		char line[32] = {};
		if (fgets(line, sizeof(line), f))
			max = strtok(line, "\n");
		fclose(f);
	}
	// the host does not meet the device's spec (its limit is under the device's, which the budget fits)
	return strf("a UDP socket's %s buffer: the budget needs %lld bytes, the host's kernel gives %d (net.core.%s is "
		    "%s%s): raise it to at least %d (sysctl -w net.core.%s=%d), or run the node with CAP_NET_ADMIN",
		    opt == SO_RCVBUF ? "receive" : "send", (long long)2 * half, got, limit, max.c_str(),
		    device_max > 0 ? strf(", the device's %lld", (long long)device_max).c_str() : "", half, limit, half);
}

std::string udp_bufs_short(const UdpBufs &b)
{
	const int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
	if (fd < 0)
		return strf("cannot make a UDP socket: %s", strerror(errno));
	std::string why = udp_buf(fd, SO_RCVBUFFORCE, SO_RCVBUF, std::max(b.in, b.multicast), b.max.rmem);
	if (why.empty())
		why = udp_buf(fd, SO_SNDBUFFORCE, SO_SNDBUF, b.out, b.max.wmem);
	close(fd);
	return why;
}

int udp_bind(const std::string &ip, int port, const UdpBufs &b)
{
	int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
	sockaddr_in a = must_addr(ip, port);
	if (fd < 0 || bind(fd, (sockaddr *)&a, sizeof(a)) != 0)
		die("cannot bind UDP %s:%d: %s", ip.c_str(), port, strerror(errno));
	for (const std::string &why : { udp_buf(fd, SO_RCVBUFFORCE, SO_RCVBUF, b.in, b.max.rmem),
					 udp_buf(fd, SO_SNDBUFFORCE, SO_SNDBUF, b.out, b.max.wmem) })
		if (!why.empty())
			die("%s", why.c_str());
	return fd;
}

void udp_send(int fd, const std::string &ip, int port, const Msg &m)
{
	sockaddr_in a;
	if (!addr_of(ip, port, a))
		return;
	MsgHeader h = m.h;
	h.bytes = m.data.size();
	iovec iov[2] = { { &h, sizeof(h) }, { (void *)m.data.data(), m.data.size() } };
	msghdr mh{};
	mh.msg_name = &a;
	mh.msg_namelen = sizeof(a);
	mh.msg_iov = iov;
	mh.msg_iovlen = m.data.empty() ? 1 : 2;
	sendmsg(fd, &mh, MSG_DONTWAIT);		// lost if it cannot go now, as on a network
}

int udp_recv(int fd, Msg &m, std::string &ip, int &port)
{
	static thread_local std::vector<char> buf(MAX_DATAGRAM + 1);
	sockaddr_in a{};
	socklen_t len = sizeof(a);
	ssize_t r;
	do
		r = recvfrom(fd, buf.data(), buf.size(), MSG_DONTWAIT, (sockaddr *)&a, &len);
	while (r < 0 && errno == EINTR);
	if (r < 0)
		return errno == EAGAIN || errno == EWOULDBLOCK ? 0 : -1;
	if (r < (ssize_t)sizeof(m.h))
		return -1;
	memcpy(&m.h, buf.data(), sizeof(m.h));
	if (m.h.magic != MSG_MAGIC || m.h.version != MSG_VERSION || m.h.bytes != (uint64_t)r - sizeof(m.h))
		return -1;
	m.data.assign(buf.data() + sizeof(m.h), buf.data() + r);
	char s[INET_ADDRSTRLEN];
	ip = inet_ntop(AF_INET, &a.sin_addr, s, sizeof(s)) ? s : "";
	port = ntohs(a.sin_port);
	return 1;
}

uint32_t ipv4_bits(const std::string &ip)
{
	in_addr a{};
	return inet_pton(AF_INET, ip.c_str(), &a) == 1 ? a.s_addr : 0;
}

std::string ipv4_text(uint32_t bits)
{
	in_addr a{};
	a.s_addr = bits;
	char s[INET_ADDRSTRLEN];
	return inet_ntop(AF_INET, &a, s, sizeof(s)) ? s : "";
}

int multicast_rx(const std::string &group, int port, const std::string &if_ip, const UdpBufs &b)
{
	int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
	int one = 1;
	setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	sockaddr_in a = must_addr(group, port);
	ip_mreq mr{};
	mr.imr_multiaddr = a.sin_addr;
	mr.imr_interface = must_addr(if_ip, 0).sin_addr;
	if (fd < 0 || bind(fd, (sockaddr *)&a, sizeof(a)) != 0 ||
	    setsockopt(fd, IPPROTO_IP, IP_ADD_MEMBERSHIP, &mr, sizeof(mr)) != 0)
		die("cannot receive multicast %s:%d on %s: %s", group.c_str(), port, if_ip.c_str(), strerror(errno));
	if (const std::string why = udp_buf(fd, SO_RCVBUFFORCE, SO_RCVBUF, b.multicast, b.max.rmem); !why.empty())
		die("%s", why.c_str());
	return fd;
}

void multicast_setup(int fd, const std::string &if_ip, int ttl, bool loop)
{
	in_addr ifa = must_addr(if_ip, 0).sin_addr;
	unsigned char t = (unsigned char)ttl, l = loop ? 1 : 0;
	if (setsockopt(fd, IPPROTO_IP, IP_MULTICAST_IF, &ifa, sizeof(ifa)) != 0 ||
	    setsockopt(fd, IPPROTO_IP, IP_MULTICAST_TTL, &t, sizeof(t)) != 0 ||
	    setsockopt(fd, IPPROTO_IP, IP_MULTICAST_LOOP, &l, sizeof(l)) != 0)
		die("cannot send multicast from %s: %s", if_ip.c_str(), strerror(errno));
}
