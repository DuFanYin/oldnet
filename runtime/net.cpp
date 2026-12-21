#include "runtime/net.h"


#include <arpa/inet.h>
#include <netinet/in.h>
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

// ---------------------------------------------------------------- datagrams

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
	std::string why = udp_buf(fd, SO_RCVBUFFORCE, SO_RCVBUF, b.in, b.max.rmem);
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

}	// namespace runtime
