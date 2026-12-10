#include "swarm/net/net.h"

#include <fcntl.h>
#include <poll.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

#include "model/util.h"

uint64_t now_ns()
{
	return mono_ns();
}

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

// small messages must not wait for Nagle; large buffers; a peer that acknowledges nothing for
// TCP_TIMEOUT_MS closes the connection (also through keepalives when nothing is being sent)
static void tune(int fd)
{
	int one = 1, buf = 8 << 20, tmo = TCP_TIMEOUT_MS, idle = 5, intvl = 2, cnt = 10;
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
	int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
	int one = 1;
	setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	sockaddr_in a = must_addr(ip, port);
	if (fd < 0 || bind(fd, (sockaddr *)&a, sizeof(a)) != 0 || listen(fd, 256) != 0)
		die("cannot listen on %s:%d: %s", ip.c_str(), port, strerror(errno));
	return fd;
}

int accept_one(int lfd)
{
	int fd = accept4(lfd, nullptr, nullptr, SOCK_CLOEXEC);
	if (fd >= 0)
		tune(fd);
	return fd;
}

int connect_to(const std::string &ip, int port, int timeout_ms)
{
	sockaddr_in a;
	if (!addr_of(ip, port, a))
		return -1;
	const uint64_t end = now_ns() + (uint64_t)timeout_ms * 1000000;
	for (;;) {
		// non-blocking, waited for no longer than what is left: a peer whose packets are dropped
		// would hold a blocking connect for the kernel's SYN timeout, minutes
		int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
		if (fd < 0)
			return -1;
		tune(fd);
		int r = connect(fd, (sockaddr *)&a, sizeof(a));
		if (r != 0 && errno == EINPROGRESS) {
			const uint64_t now = now_ns();
			pollfd p = { fd, POLLOUT, 0 };
			const int left = now < end ? (int)((end - now) / 1000000) + 1 : 1;
			int err = ETIMEDOUT;
			if (poll(&p, 1, left) == 1) {
				socklen_t len = sizeof(err);
				getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len);
			}
			r = err ? -1 : 0;
		}
		if (r == 0) {
			fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) & ~O_NONBLOCK);
			return fd;
		}
		close(fd);
		if (now_ns() > end)
			return -1;
		usleep(20000);
	}
}

static bool read_full(int fd, void *buf, size_t n)
{
	char *p = (char *)buf;
	while (n) {
		ssize_t r = read(fd, p, n);
		if (r == 0)
			return false;
		if (r < 0) {
			if (errno == EINTR)
				continue;
			return false;		// the peer is gone (reset, timed out, unreachable)
		}
		p += r;
		n -= r;
	}
	return true;
}

bool read_msg(int fd, Msg &m)
{
	if (!read_full(fd, &m.h, sizeof(m.h)))
		return false;
	if (m.h.magic != MSG_MAGIC || m.h.version != MSG_VERSION || m.h.bytes > (1u << 30))
		return false;
	m.data.resize(m.h.bytes);
	return !m.h.bytes || read_full(fd, m.data.data(), m.h.bytes);
}

// ---------------------------------------------------------------- datagrams

int udp_bind(const std::string &ip, int port)
{
	int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
	int buf = 8 << 20;
	if (setsockopt(fd, SOL_SOCKET, SO_RCVBUFFORCE, &buf, sizeof(buf)) != 0)
		setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
	if (setsockopt(fd, SOL_SOCKET, SO_SNDBUFFORCE, &buf, sizeof(buf)) != 0)
		setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
	sockaddr_in a = must_addr(ip, port);
	if (fd < 0 || bind(fd, (sockaddr *)&a, sizeof(a)) != 0)
		die("cannot bind UDP %s:%d: %s", ip.c_str(), port, strerror(errno));
	return fd;
}

void udp_send(int fd, const std::string &ip, int port, const Msg &m)
{
	sockaddr_in a;
	if (!addr_of(ip, port, a))
		return;
	MsgHeader h = m.h;
	h.bytes = m.data.size();
	h.sent_ns = now_ns();
	iovec iov[2] = { { &h, sizeof(h) }, { (void *)m.data.data(), m.data.size() } };
	msghdr mh{};
	mh.msg_name = &a;
	mh.msg_namelen = sizeof(a);
	mh.msg_iov = iov;
	mh.msg_iovlen = m.data.empty() ? 1 : 2;
	sendmsg(fd, &mh, MSG_DONTWAIT);		// lost if it cannot go now, as on a network
}

bool udp_recv(int fd, Msg &m, std::string &ip, int &port)
{
	static thread_local std::vector<char> buf(MAX_DATAGRAM + 1);
	sockaddr_in a{};
	socklen_t len = sizeof(a);
	ssize_t r;
	do
		r = recvfrom(fd, buf.data(), buf.size(), MSG_DONTWAIT, (sockaddr *)&a, &len);
	while (r < 0 && errno == EINTR);
	if (r < (ssize_t)sizeof(m.h))
		return false;
	memcpy(&m.h, buf.data(), sizeof(m.h));
	if (m.h.magic != MSG_MAGIC || m.h.version != MSG_VERSION || m.h.bytes != (uint64_t)r - sizeof(m.h))
		return false;
	m.data.assign(buf.data() + sizeof(m.h), buf.data() + r);
	char s[INET_ADDRSTRLEN];
	ip = inet_ntop(AF_INET, &a.sin_addr, s, sizeof(s)) ? s : "";
	port = ntohs(a.sin_port);
	return true;
}

int multicast_rx(const std::string &group, int port, const std::string &if_ip)
{
	int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
	int one = 1, buf = 8 << 20;
	setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	if (setsockopt(fd, SOL_SOCKET, SO_RCVBUFFORCE, &buf, sizeof(buf)) != 0)
		setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
	sockaddr_in a = must_addr(group, port);
	ip_mreq mr{};
	mr.imr_multiaddr = a.sin_addr;
	mr.imr_interface = must_addr(if_ip, 0).sin_addr;
	if (fd < 0 || bind(fd, (sockaddr *)&a, sizeof(a)) != 0 ||
	    setsockopt(fd, IPPROTO_IP, IP_ADD_MEMBERSHIP, &mr, sizeof(mr)) != 0)
		die("cannot receive multicast %s:%d on %s: %s", group.c_str(), port, if_ip.c_str(), strerror(errno));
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

// ---------------------------------------------------------------- sender

Sender::Sender(size_t cap) : s(std::make_shared<Shared>())
{
	s->cap = cap;
}

void Sender::start_to(const std::string &ip, int port, int timeout_ms)
{
	std::thread([sh = s, ip, port, timeout_ms] {
		const int fd = connect_to(ip, port, timeout_ms);
		if (fd < 0) {
			sh->dead_at = now_ns();
			sh->dead = true;
		}
		for (;;) {
			Msg m;
			{
				std::unique_lock<std::mutex> g(sh->mu);
				sh->cv.wait(g, [&] { return sh->stopping || !sh->q.empty(); });
				if (sh->stopping)
					break;
				m = std::move(sh->q.front());
				sh->q.pop_front();
				sh->bytes -= m.data.size();
				if (sh->dead) {		// never connected, or a write failed: dropped
					sh->dropped++;
					continue;
				}
			}
			m.h.sent_ns = now_ns();
			iovec iov[2] = { { &m.h, sizeof(m.h) }, { m.data.data(), m.data.size() } };
			const int cnt = m.data.empty() ? 1 : 2;
			int idx = 0;		// the first piece not yet written whole
			while (idx < cnt) {
				ssize_t w = writev(fd, iov + idx, cnt - idx);
				if (w < 0) {
					if (errno == EINTR)
						continue;
					std::lock_guard<std::mutex> g(sh->mu);	// the peer is gone: the rest dropped
					sh->dead_at = now_ns();
					sh->dead = true;
					sh->dropped += 1 + sh->q.size();
					sh->q.clear();
					sh->bytes = 0;
					break;
				}
				while (w > 0) {
					const size_t take = (size_t)w < iov[idx].iov_len ? (size_t)w : iov[idx].iov_len;
					iov[idx].iov_base = (char *)iov[idx].iov_base + take;
					iov[idx].iov_len -= take;
					w -= take;
					if (iov[idx].iov_len == 0)
						idx++;
				}
			}
		}
		if (fd >= 0)
			close(fd);
	}).detach();
}

void Sender::send(Msg &&m)
{
	if (s->dead)
		return;
	m.h.bytes = m.data.size();
	{
		std::lock_guard<std::mutex> g(s->mu);
		if (s->bytes + m.data.size() > s->cap) {
			s->dropped++;
			return;
		}
		s->bytes += m.data.size();
		s->q.push_back(std::move(m));
	}
	s->cv.notify_one();
}

Sender::~Sender()
{
	std::lock_guard<std::mutex> g(s->mu);
	s->stopping = true;
	s->q.clear();
	s->cv.notify_one();
}
