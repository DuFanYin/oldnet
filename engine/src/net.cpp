#include "net.h"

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
	if (fd < 0 || bind(fd, (sockaddr *)&a, sizeof(a)) != 0 || listen(fd, 16) != 0)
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

int connect_to(const std::string &ip, int port, int timeout_ms)
{
	sockaddr_in a = addr_of(ip, port);
	uint64_t end = now_ns() + (uint64_t)timeout_ms * 1000000;
	for (;;) {
		int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
		tune(fd);
		if (connect(fd, (sockaddr *)&a, sizeof(a)) == 0)
			return fd;
		close(fd);
		if (now_ns() > end)
			die("cannot connect to %s:%d: %s", ip.c_str(), port, strerror(errno));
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
		die("connection closed in the middle of a message");
	return true;
}

// ---------------------------------------------------------------- multicast

int multicast_rx(const std::string &group, int port, const std::string &if_ip)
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
	    setsockopt(fd, IPPROTO_IP, IP_ADD_MEMBERSHIP, &mr, sizeof(mr)) != 0)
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

// ---------------------------------------------------------------- sender

void Sender::start(int fd_, Trace *trace_)
{
	fd = fd_;
	trace = trace_;
	th = std::thread([this] { loop(); });
}

void Sender::send(Msg &&m)
{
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
				if (!lossy)
					die("write: %s", strerror(errno));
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
