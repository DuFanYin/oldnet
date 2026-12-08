#include "net.h"

#include <fcntl.h>
#include <poll.h>
#include <sys/prctl.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <ctime>

#include "util.h"

uint64_t now_ns()
{
	return mono_ns();
}

Msg make_msg(MsgType type, uint32_t seq, uint32_t step, int32_t pos, int32_t T)
{
	Msg m;
	m.h.magic = MSG_MAGIC;
	m.h.version = MSG_VERSION;
	m.h.type = type;
	m.h.seq = seq;
	m.h.step = step;
	m.h.pos = pos;
	m.h.T = T;
	return m;
}

static sockaddr_in addr_of(const std::string &ip, int port)
{
	sockaddr_in a{};
	a.sin_family = AF_INET;
	a.sin_port = htons(port);
	if (inet_pton(AF_INET, ip.c_str(), &a.sin_addr) != 1)
		die("bad address %s", ip.c_str());
	return a;
}

// small messages must not wait for Nagle; large buffers so that a step's state fits
static void tune(int fd)
{
	int one = 1, buf = 8 << 20;
	setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
	if (setsockopt(fd, SOL_SOCKET, SO_SNDBUFFORCE, &buf, sizeof(buf)) != 0)	// root in a node; else best effort
		setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
	if (setsockopt(fd, SOL_SOCKET, SO_RCVBUFFORCE, &buf, sizeof(buf)) != 0)
		setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
}

int listen_on(const std::string &ip, int port)
{
	int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
	int one = 1;
	setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	sockaddr_in a = addr_of(ip, port);
	if (fd < 0 || bind(fd, (sockaddr *)&a, sizeof(a)) != 0 || listen(fd, 256) != 0)
		die("cannot listen on %s:%d: %s", ip.c_str(), port, strerror(errno));
	return fd;
}

int accept_one(int lfd)
{
	int fd = accept4(lfd, nullptr, nullptr, SOCK_CLOEXEC);
	if (fd < 0)
		die("accept: %s", strerror(errno));
	tune(fd);
	return fd;
}

int connect_to(const std::string &ip, int port, int timeout_ms, bool must)
{
	sockaddr_in a = addr_of(ip, port);
	uint64_t end = now_ns() + (uint64_t)timeout_ms * 1000000;
	for (;;) {
		// non-blocking, waited for no longer than what is left: a peer whose packets are dropped
		// (cut off) would hold a blocking connect for the kernel's SYN timeout, minutes
		int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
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
			errno = err;
		}
		if (r == 0) {
			fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) & ~O_NONBLOCK);
			return fd;
		}
		close(fd);
		if (now_ns() > end) {
			if (!must)
				return -1;
			die("cannot connect to %s:%d: %s", ip.c_str(), port, strerror(errno));
		}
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
			if (errno == ECONNRESET || errno == ETIMEDOUT || errno == EHOSTUNREACH)
				return false;		// the peer is gone (the design notes)
			die("read: %s", strerror(errno));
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
	if (m.h.magic != MSG_MAGIC || m.h.version != MSG_VERSION)
		die("bad message header (magic %08x, version %u)", m.h.magic, m.h.version);
	m.data.resize(m.h.bytes);
	if (m.h.bytes && !read_full(fd, m.data.data(), m.h.bytes))
		return false;			// the peer went in the middle of a message
	return true;
}

// ---------------------------------------------------------------- multicast

void multicast_join(int fd, const std::string &group, const std::string &if_ip)
{
	ip_mreq mr{};
	mr.imr_multiaddr = addr_of(group, 0).sin_addr;
	mr.imr_interface = addr_of(if_ip, 0).sin_addr;
	if (setsockopt(fd, IPPROTO_IP, IP_ADD_MEMBERSHIP, &mr, sizeof(mr)) != 0)
		die("cannot join multicast %s on %s: %s", group.c_str(), if_ip.c_str(), strerror(errno));
}

void multicast_leave(int fd, const std::string &group, const std::string &if_ip)
{
	ip_mreq mr{};
	mr.imr_multiaddr = addr_of(group, 0).sin_addr;
	mr.imr_interface = addr_of(if_ip, 0).sin_addr;
	setsockopt(fd, IPPROTO_IP, IP_DROP_MEMBERSHIP, &mr, sizeof(mr));
}

int multicast_rx(const std::string &group, int port, const std::string &if_ip, bool join)
{
	int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
	int one = 1, buf = 8 << 20;
	setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	if (setsockopt(fd, SOL_SOCKET, SO_RCVBUFFORCE, &buf, sizeof(buf)) != 0)
		setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
	sockaddr_in a = addr_of(group, port);
	ip_mreq mr{};
	mr.imr_multiaddr = a.sin_addr;
	mr.imr_interface = addr_of(if_ip, 0).sin_addr;
	if (fd < 0 || bind(fd, (sockaddr *)&a, sizeof(a)) != 0 ||
	    (join && setsockopt(fd, IPPROTO_IP, IP_ADD_MEMBERSHIP, &mr, sizeof(mr)) != 0))
		die("cannot receive multicast %s:%d on %s: %s", group.c_str(), port, if_ip.c_str(), strerror(errno));
	return fd;
}

int multicast_tx(const std::string &group, int port, const std::string &if_ip)
{
	int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
	unsigned char ttl = 1, loop = 0;
	int buf = 8 << 20;
	if (setsockopt(fd, SOL_SOCKET, SO_SNDBUFFORCE, &buf, sizeof(buf)) != 0)
		setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
	in_addr ifa = addr_of(if_ip, 0).sin_addr;
	sockaddr_in a = addr_of(group, port);
	if (fd < 0 || setsockopt(fd, IPPROTO_IP, IP_MULTICAST_IF, &ifa, sizeof(ifa)) != 0 ||
	    setsockopt(fd, IPPROTO_IP, IP_MULTICAST_TTL, &ttl, sizeof(ttl)) != 0 ||
	    setsockopt(fd, IPPROTO_IP, IP_MULTICAST_LOOP, &loop, sizeof(loop)) != 0 ||
	    connect(fd, (sockaddr *)&a, sizeof(a)) != 0)
		die("cannot send multicast to %s:%d from %s: %s", group.c_str(), port, if_ip.c_str(), strerror(errno));
	return fd;
}

bool read_datagram(int fd, Msg &m)
{
	static thread_local std::vector<char> buf(MAX_DATAGRAM + 1);
	ssize_t r;
	do
		r = recv(fd, buf.data(), buf.size(), 0);
	while (r < 0 && errno == EINTR);
	if (r < 0)
		die("recv: %s", strerror(errno));
	if ((size_t)r < sizeof(m.h))
		return false;
	memcpy(&m.h, buf.data(), sizeof(m.h));
	if (m.h.magic != MSG_MAGIC || m.h.version != MSG_VERSION || m.h.bytes != (uint64_t)r - sizeof(m.h))
		return false;
	m.data.assign(buf.data() + sizeof(m.h), buf.data() + r);
	return true;
}

// ---------------------------------------------------------------- trace

void Trace::add(EventKind k, uint32_t seq, uint32_t step, uint32_t a, uint64_t b, uint64_t t)
{
	Event e{ t ? t : now_ns(), b, seq, step, a, (uint16_t)k, (uint16_t)node };
	std::lock_guard<std::mutex> g(mu);
	ev.push_back(e);
}

void Trace::write(const std::string &path)
{
	std::lock_guard<std::mutex> g(mu);
	FILE *f = fopen(path.c_str(), "wb");
	if (!f || fwrite(ev.data(), sizeof(Event), ev.size(), f) != ev.size())
		die("cannot write the trace %s", path.c_str());
	fclose(f);
}

int udp_bind(const std::string &ip, int port)
{
	int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
	sockaddr_in a = addr_of(ip, port);
	if (fd < 0 || bind(fd, (sockaddr *)&a, sizeof(a)) != 0)
		die("cannot bind UDP %s:%d: %s", ip.c_str(), port, strerror(errno));
	return fd;
}

int udp_socket()
{
	int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
	if (fd < 0)
		die("socket: %s", strerror(errno));
	return fd;
}

void udp_send(int fd, const std::string &ip, int port, const Msg &m)
{
	sockaddr_in a = addr_of(ip, port);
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

std::vector<Msg> probe_many(const std::vector<std::pair<std::string, int>> &addrs, const Msg &hello, int timeout_ms,
			    int need)
{
	int yes = 0;
	const size_t n = addrs.size();
	std::vector<Msg> out(n);
	std::vector<int> fd(n, -1), state(n, 0);	// 0 connecting, 1 waiting for the answer, 2 done
	std::vector<std::vector<char>> buf(n);
	MsgHeader h = hello.h;
	h.bytes = hello.data.size();
	std::vector<char> wire(sizeof(h) + hello.data.size());
	memcpy(wire.data(), &h, sizeof(h));
	if (!hello.data.empty())
		memcpy(wire.data() + sizeof(h), hello.data.data(), hello.data.size());
	for (size_t i = 0; i < n; i++) {
		fd[i] = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
		sockaddr_in a = addr_of(addrs[i].first, addrs[i].second);
		if (fd[i] < 0 || (connect(fd[i], (sockaddr *)&a, sizeof(a)) != 0 && errno != EINPROGRESS))
			state[i] = 2;
	}
	const uint64_t end = now_ns() + (uint64_t)timeout_ms * 1000000;
	for (;;) {
		std::vector<pollfd> pf;
		std::vector<size_t> who;
		for (size_t i = 0; i < n; i++)
			if (state[i] < 2) {
				pf.push_back({ fd[i], (short)(state[i] == 0 ? POLLOUT : POLLIN), 0 });
				who.push_back(i);
			}
		const uint64_t now = now_ns();
		if (pf.empty() || now >= end || (need > 0 && yes >= need))
			break;
		if (poll(pf.data(), pf.size(), (int)((end - now) / 1000000) + 1) < 0 && errno != EINTR)
			break;
		for (size_t k = 0; k < pf.size(); k++) {
			const size_t i = who[k];
			if (!pf[k].revents)
				continue;
			if (state[i] == 0) {
				int err = 0;
				socklen_t len = sizeof(err);
				getsockopt(fd[i], SOL_SOCKET, SO_ERROR, &err, &len);
				if (err || (pf[k].revents & (POLLERR | POLLHUP)) ||
				    write(fd[i], wire.data(), wire.size()) != (ssize_t)wire.size()) {
					state[i] = 2;
					continue;
				}
				state[i] = 1;
				continue;
			}
			char tmp[4096];
			const ssize_t r = read(fd[i], tmp, sizeof(tmp));
			if (r <= 0) {
				state[i] = 2;
				continue;
			}
			buf[i].insert(buf[i].end(), tmp, tmp + r);
			if (buf[i].size() >= sizeof(MsgHeader)) {
				MsgHeader rh;
				memcpy(&rh, buf[i].data(), sizeof(rh));
				if (rh.magic != MSG_MAGIC || rh.version != MSG_VERSION) {
					state[i] = 2;
					continue;
				}
				if (buf[i].size() >= sizeof(rh) + rh.bytes) {
					out[i].h = rh;
					out[i].data.assign(buf[i].begin() + sizeof(rh), buf[i].begin() + sizeof(rh) + rh.bytes);
					state[i] = 2;
					yes += rh.flags == 1;
				}
			}
		}
	}
	for (int f : fd)
		if (f >= 0)
			close(f);
	return out;
}

// ---------------------------------------------------------------- sender

void Sender::start(int fd_, Trace *trace_)
{
	fd = fd_;
	trace = trace_;
	th = std::thread([this] { loop(); });
}

void Sender::start_to(const std::string &ip_, int port_, int timeout_ms_, Trace *trace_)
{
	ip = ip_;
	port = port_;
	timeout_ms = timeout_ms_;
	fd = -1;
	trace = trace_;
	th = std::thread([this] { loop(); });
}

void Sender::send(Msg &&m)
{
	if (dead)
		return;
	m.h.bytes = m.data.size();
	{
		std::lock_guard<std::mutex> g(mu);
		q.push_back(std::move(m));
	}
	cv.notify_one();
}

void Sender::stop()
{
	{
		std::lock_guard<std::mutex> g(mu);
		stopping = true;
	}
	cv.notify_one();
	if (th.joinable())
		th.join();
	if (fd >= 0)
		close(fd);
	fd = -1;
}

void Sender::loop()
{
	prctl(PR_SET_TIMERSLACK, 1UL);	// waits of microseconds (pad), not the default 50 us more
	if (fd < 0 && !ip.empty()) {	// start_to: the connection made here, not by the caller
		fd = connect_to(ip, port, timeout_ms, false);
		if (fd < 0) {
			dead_at = now_ns();
			dead = true;
		}
	}
	for (;;) {
		Msg m;
		{
			std::unique_lock<std::mutex> g(mu);
			cv.wait(g, [this] { return stopping || !q.empty(); });
			if (q.empty())
				return;
			m = std::move(q.front());
			q.pop_front();
		}
		if (dead) {		// never connected, or a write failed: dropped
			dropped++;
			continue;
		}
		m.h.sent_ns = now_ns();
		if (trace)
			trace->add(EV_SEND_START, m.h.seq, m.h.step, m.h.type, 0, m.h.sent_ns);
		if (pad > 0 && last_cost)	// the slower machine's send, its cost the last one's
			sleep_ns((uint64_t)(pad * last_cost));
		const uint64_t c0 = thread_cpu_ns();
		iovec iov[2] = { { &m.h, sizeof(m.h) }, { m.data.data(), m.data.size() } };
		const int cnt = m.data.empty() ? 1 : 2;
		int idx = 0;		// first piece not yet written whole
		while (idx < cnt) {
			ssize_t w = writev(fd, iov + idx, cnt - idx);
			if (w < 0) {
				if (errno == EINTR)
					continue;
				if (!lossy) {		// the peer is gone: drop the rest from now on
					if (errno != EPIPE && errno != ECONNRESET && errno != ETIMEDOUT && errno != EHOSTUNREACH)
						die("write: %s", strerror(errno));
					dead_at = now_ns();
					dead = true;
					std::lock_guard<std::mutex> g(mu);
					q.clear();
				}
				dropped++;
				break;
			}
			while (w > 0) {
				size_t take = (size_t)w < iov[idx].iov_len ? (size_t)w : iov[idx].iov_len;
				iov[idx].iov_base = (char *)iov[idx].iov_base + take;
				iov[idx].iov_len -= take;
				w -= take;
				if (iov[idx].iov_len == 0)
					idx++;
			}
		}
		last_cost = thread_cpu_ns() - c0;
		if (trace)
			trace->add(EV_SEND_DONE, m.h.seq, m.h.step, m.h.type, 0);
	}
}
