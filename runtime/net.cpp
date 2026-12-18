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
#include <ctime>
#include <format>
#include <stdexcept>
#include <system_error>

#include "device/clock.h"
#include "protocol/pieces.h"

using namespace device;
using namespace protocol;

namespace runtime {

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
		throw std::runtime_error(std::format("bad address {}", ip));
	return a;
}

// small messages must not wait for Nagle; a peer that acknowledges nothing for tcp_timeout_ms closes the
// connection (also through keepalives when nothing is being sent). The kernel keeps these times: the device's, as
// the host waits them (device/clock.h)
void tune(int fd)
{
	int one = 1, buf = tcp_buf, tmo = host_ms(tcp_timeout_ms), idle = (host_ms(5000) + 999) / 1000,
	    intvl = (host_ms(2000) + 999) / 1000, cnt = 10;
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
		throw std::system_error(errno, std::generic_category(), std::format("cannot listen on {}:{}", ip, port));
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
		const int r = poll(&q, 1, host_ms(give_up_ms));
		if (r > 0)
			err = connect_error(fd);
		else if (r < 0 && errno != EINTR)
			err = errno;
		else if ((waited += r == 0 ? give_up_ms : 0) >= ms || give_up())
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
		while ((r0 = poll(&q, 1, host_ms(std::min(give_up_ms, ms - waited)))) == 0 || (r0 < 0 && errno == EINTR)) {
			waited += r0 == 0 ? std::min(give_up_ms, ms - waited) : 0;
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
	const uint64_t end = device_ns() + (uint64_t)timeout_ms * 1000000;
	constexpr int ask_ms = 200;	// give_up() asked at least this often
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
				const uint64_t now = device_ns();
				const int left = now < end ? (int)((end - now) / 1000000) + 1 : 1;
				pollfd p = { fd, POLLOUT, 0 };
				const int n = poll(&p, 1, host_ms(give_up ? std::min(left, ask_ms) : left));
				if (n == 1) {
					socklen_t len = sizeof(err);
					getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len);
					break;
				}
				if ((n < 0 && errno != EINTR) || device_ns() >= end || given_up())
					break;
			}
			r = err ? -1 : 0;
		}
		if (r == 0) {
			fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) & ~O_NONBLOCK);
			return fd;
		}
		close(fd);
		if (device_ns() > end || given_up())
			return -1;
		sleep_ns((uint64_t)(connect_retry_s * 1e9));
	}
}

// ---------------------------------------------------------------- datagrams

UdpBuffers udp_bufs(const Layout &layout, const Link &link, const Settings &set, uint64_t sum_token, uint64_t hand_token,
		 uint64_t head_token)
{
	const size_t C = (size_t)std::max(set.chunk_len, 1), D = (size_t)std::max(link.datagram_max, 1);
	const int64_t hand = hand_token ? (int64_t)pieces_in(C * hand_token, D) : 0,
		      sum = sum_token && layout.P > 1 ? (int64_t)pieces_in(C * sum_token, D) : 0,
		      per_shard = (layout.N + layout.S - 1) / std::max(layout.S, 1);	// the nodes of a shard
	// the head's: the most shards a partner gives the best of (rank 0's stages: G - 1 over P, rounded up, of P
	// shards each); on the last stage's multicast socket the others' partial sums, of 8 bytes for each of its
	// rows' best and its stages' shards', on another stage's the head's input
	const int64_t served = (int64_t)layout.head_served(layout.shard(layout.G - 1, 0)).size(),
		      head = std::max<int64_t>((layout.P - 1) * (int64_t)pieces_in(8 * (size_t)(1 + served), D),
					       head_token ? (int64_t)pieces_in(head_token, D) : 0);
	UdpBuffers b;
	b.in = (hand + served + small_datagrams) * datagram_charge;
	b.out = (per_shard * hand + sum + small_datagrams) * datagram_charge;
	b.multicast = layout.S > 1 ? ((layout.P - 1) * sum + head + small_datagrams) * datagram_charge : 0;
	return b;
}

// what one buffer asks of the device's limit (the kernel doubles it): "" if it fits, else why not
std::string buf_over(const char *what, int64_t asked, int64_t limit, const char *name)
{
	if (limit <= 0 || asked <= limit)
		return "";
	return std::format("{} asks {} bytes, more than the device's net.core.{}, {} (the plan's socket_max)", what,
		    asked, name, limit);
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
		return why;	// the plan's budget is refused before this (runtime/node/budget.h)
	if (setsockopt(fd, SOL_SOCKET, force, &half, sizeof(half)) != 0)
		setsockopt(fd, SOL_SOCKET, opt, &half, sizeof(half));
	int got = 0;
	socklen_t n = sizeof(got);
	if (getsockopt(fd, SOL_SOCKET, opt, &got, &n) != 0)
		return std::format("cannot read a UDP socket's buffer: {}", strerror(errno));
	if ((int64_t)got >= 2 * (int64_t)half)
		return "";
	std::string max = "?";
	if (FILE *f = fopen(std::format("/proc/sys/net/core/{}", limit).c_str(), "r")) {
		char line[32] = {};
		if (fgets(line, sizeof(line), f))
			max = strtok(line, "\n");
		fclose(f);
	}
	// the host does not meet the device's spec (its limit is under the device's, which the budget fits)
	return std::format("a UDP socket's {} buffer: the budget needs {} bytes, the host's kernel gives {} (net.core.{} is "
		    "{}{}): raise it to at least {} (sysctl -w net.core.{}={}), or run the node with CAP_NET_ADMIN",
		    opt == SO_RCVBUF ? "receive" : "send", 2 * (int64_t)half, got, limit, max,
		    device_max > 0 ? std::format(", the device's {}", device_max) : "", half, limit, half);
}

std::string udp_bufs_short(const UdpBuffers &b)
{
	const int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
	if (fd < 0)
		return std::format("cannot make a UDP socket: {}", strerror(errno));
	std::string why = udp_buf(fd, SO_RCVBUFFORCE, SO_RCVBUF, std::max(b.in, b.multicast), b.max.rmem);
	if (why.empty())
		why = udp_buf(fd, SO_SNDBUFFORCE, SO_SNDBUF, b.out, b.max.wmem);
	close(fd);
	return why;
}

int udp_bind(const std::string &ip, int port, const UdpBuffers &b)
{
	int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
	sockaddr_in a = must_addr(ip, port);
	if (fd < 0 || bind(fd, (sockaddr *)&a, sizeof(a)) != 0)
		throw std::system_error(errno, std::generic_category(), std::format("cannot bind UDP {}:{}", ip, port));
	for (const std::string &why : { udp_buf(fd, SO_RCVBUFFORCE, SO_RCVBUF, b.in, b.max.rmem),
					 udp_buf(fd, SO_SNDBUFFORCE, SO_SNDBUF, b.out, b.max.wmem) })
		if (!why.empty())
			throw std::runtime_error(why);
	return fd;
}

void stamp_arrivals(int fd)
{
	const int on = 1;
	if (setsockopt(fd, SOL_SOCKET, SO_TIMESTAMPNS, &on, sizeof(on)) != 0)
		throw std::system_error(errno, std::generic_category(), "cannot have the kernel stamp a UDP socket's datagrams");
}

bool udp_addr(const std::string &ip, int port, sockaddr_in &a)
{
	return addr_of(ip, port, a);
}

int udp_send(int fd, const sockaddr_in &to, const MsgHeader &h, const char *data, size_t bytes)
{
	MsgHeader g = h;
	g.bytes = bytes;
	iovec iov[2] = { { &g, sizeof(g) }, { (void *)data, bytes } };
	msghdr mh{};
	mh.msg_name = (void *)&to;
	mh.msg_namelen = sizeof(to);
	mh.msg_iov = iov;
	mh.msg_iovlen = bytes ? 2 : 1;
	return sendmsg(fd, &mh, MSG_DONTWAIT) < 0 ? errno : 0;	// lost if it cannot go now, as on a network
}

int UdpIn::recv(int fd)
{
	iovec v{ buf.get(), max_datagram + 1 };
	alignas(cmsghdr) char ctl[CMSG_SPACE(sizeof(timespec))];
	msghdr h{};
	h.msg_name = &from_;
	h.msg_namelen = sizeof(from_);
	h.msg_iov = &v;
	h.msg_iovlen = 1;
	h.msg_control = ctl;
	h.msg_controllen = sizeof(ctl);
	ssize_t r;
	do
		r = recvmsg(fd, &h, MSG_DONTWAIT);
	while (r < 0 && errno == EINTR);
	if (r < 0)
		return errno == EAGAIN || errno == EWOULDBLOCK ? 0 : -1;
	got = (size_t)r;
	at = 0;
	for (cmsghdr *c = CMSG_FIRSTHDR(&h); c; c = CMSG_NXTHDR(&h, c))
		if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_TIMESTAMPNS) {
			timespec stamp, real;
			memcpy(&stamp, CMSG_DATA(c), sizeof(stamp));
			clock_gettime(CLOCK_REALTIME, &real);
			const int64_t mono = (int64_t)host_ns();
			auto ns = [](const timespec &t) { return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec; };
			const int64_t ago = std::max<int64_t>(0, ns(real) - ns(stamp));	// before now; a stamp not yet: now
			at = device_at((uint64_t)std::max<int64_t>(1, mono - ago));	// the host's time, on the device's clock
		}
	return 1;
}

bool UdpIn::msg(Msg &m, sockaddr_in &from) const
{
	if (got < sizeof(m.h))
		return false;
	memcpy(&m.h, buf.get(), sizeof(m.h));
	if (m.h.magic != msg_magic || m.h.version != msg_version || m.h.bytes != (uint64_t)got - sizeof(m.h))
		return false;
	m.data.assign(buf.get() + sizeof(m.h), buf.get() + got);
	from = from_;
	return true;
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

int multicast_rx(const std::string &group, int port, const std::string &if_ip, const UdpBuffers &b)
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
		throw std::system_error(errno, std::generic_category(), std::format("cannot receive multicast {}:{} on {}", group, port, if_ip));
	if (const std::string why = udp_buf(fd, SO_RCVBUFFORCE, SO_RCVBUF, b.multicast, b.max.rmem); !why.empty())
		throw std::runtime_error(why);
	return fd;
}

void multicast_setup(int fd, const std::string &if_ip, int ttl, bool loop)
{
	in_addr ifa = must_addr(if_ip, 0).sin_addr;
	unsigned char t = (unsigned char)ttl, l = loop ? 1 : 0;
	if (setsockopt(fd, IPPROTO_IP, IP_MULTICAST_IF, &ifa, sizeof(ifa)) != 0 ||
	    setsockopt(fd, IPPROTO_IP, IP_MULTICAST_TTL, &t, sizeof(t)) != 0 ||
	    setsockopt(fd, IPPROTO_IP, IP_MULTICAST_LOOP, &l, sizeof(l)) != 0)
		throw std::system_error(errno, std::generic_category(), std::format("cannot send multicast from {}", if_ip));
}

}	// namespace runtime
