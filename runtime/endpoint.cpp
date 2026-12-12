#include "runtime/endpoint.h"

#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>

#include "protocol/relay.h"
#include "runtime/log.h"

namespace {

constexpr uint64_t MAX_MSG = 1u << 30;		// data of a message, at most: more is not a message
constexpr size_t STAGE = 64u << 10;		// a reader's buffer: small messages, many a read
constexpr uint64_t FULL_WAIT_NS = 100000000;	// no descriptors left: connections taken again after this

uint64_t ns_of(double s) { return (uint64_t)(s * 1e9); }

// a socket a coroutine owns: in the loop while it has it, closed when it ends or is destroyed
struct Owned {
	Loop &loop;
	int fd = -1;
	explicit Owned(Loop &l, int f = -1) : loop(l) { reset(f); }
	Owned(const Owned &) = delete;
	Owned &operator=(const Owned &) = delete;
	~Owned() { reset(); }
	void reset(int f = -1)
	{
		if (fd >= 0) {
			loop.remove(fd);
			close(fd);
		}
		fd = f;
		if (fd >= 0)
			loop.add(fd);
	}
};

// an outgoing connection ended by the peer or broken: the peer never writes on it, so what comes is its end
bool gone(int fd)
{
	char b[256];
	for (;;) {
		const ssize_t r = recv(fd, b, sizeof(b), MSG_DONTWAIT);
		if (r > 0)
			continue;
		if (r == 0)
			return true;
		return errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR;
	}
}

} // namespace

Endpoint::Endpoint(const Plan &p, int id_, const std::string &ip_, int port_, Loop &l, std::function<void(Msg &&)> d)
	: plan(p), id(id_), ip(ip_), port(port_), loop(l), deliver(std::move(d)), tasks(l)
{
}

Endpoint::~Endpoint()
{
	tasks.clear();
	for (int *fd : { &lfd, &udp, &mc_rx })
		if (*fd >= 0) {
			loop.remove(*fd);
			close(*fd);
			*fd = -1;
		}
}

void Endpoint::start()
{
	lfd = listen_on(ip, port);
	loop.add(lfd);
	udp = udp_bind(ip, port);
	loop.add(udp);
	if (plan.multicast_port > 0)
		multicast_setup(udp, ip, plan.multicast_ttl, plan.multicast_loop);
	tasks.spawn(acceptor());
	tasks.spawn(datagrams(udp, false, 0));
}

void Endpoint::log(const std::string &line)
{
	log_line(line);
}

std::string Endpoint::counts_line() const
{
	char b[400];
	snprintf(b, sizeof(b),
		 "messages in: %llu tcp, %llu udp, %llu multicast, %llu bytes; out: %llu tcp, %llu udp, %llu multicast, "
		 "%llu bytes; dropped going out %llu; connections %zu out, %zu in",
		 (unsigned long long)counts.in_tcp, (unsigned long long)counts.in_udp, (unsigned long long)counts.in_mc,
		 (unsigned long long)counts.in_bytes, (unsigned long long)counts.out_tcp, (unsigned long long)counts.out_udp,
		 (unsigned long long)counts.out_mc, (unsigned long long)counts.out_bytes, (unsigned long long)counts.lost,
		 connections_out(), connections_in());
	return b;
}

size_t Endpoint::connections_out() const
{
	size_t n = 0;
	for (const auto &[k, p] : peers)
		n += p.st == ConnState::CONNECTING || p.st == ConnState::UP;
	return n;
}

bool Endpoint::where(int to, std::string &ip_, int &port_) const
{
	if (to >= 0 && to < (int)plan.addr.size()) {
		ip_ = plan.addr[to].first;
		port_ = plan.addr[to].second;
		return true;
	}
	auto it = learned.find(to);
	if (it == learned.end())
		return false;
	ip_ = it->second.first;
	port_ = it->second.second;
	return true;
}

// A message this process passes on from a client (K_RELAY) carries where the client is, if it learnt it (learn),
// and nothing else does: the node it goes to learns it too
void Endpoint::carry(Msg &m) const
{
	if (m.h.type != K_RELAY)
		return;
	m.h.aux = 0;
	m.h.aux2 = 0;
	auto it = learned.find(relayed_from(m));
	if (it == learned.end())
		return;
	m.h.aux2 = ipv4_bits(it->second.first);
	m.h.aux = it->second.second;
}

// A client's address, from a message that came: a datagram from the client (from_ip: where it came from; a node
// passes a client's messages on as its own, so a datagram from a node says nothing of a client), or a message a
// node passed on from the client that carries where that node learnt it is (carry), by datagram or connection
void Endpoint::learn(const Msg &m, const std::string *from_ip, int from_port)
{
	const int nodes = (int)plan.addr.size();
	if (from_ip && m.h.src >= nodes)
		learned[m.h.src] = { *from_ip, from_port };
	if (m.h.type == K_RELAY && m.h.aux > 0) {
		const int c = relayed_from(m);
		if (c >= nodes && c != id)
			learned[c] = { ipv4_text(m.h.aux2), m.h.aux };
	}
}

// to itself: handled in the loop's next pass, not inside the call that sent it; as it would come
void Endpoint::self(Msg &&m)
{
	m.h.bytes = m.data.size();
	auto p = std::make_shared<Msg>(std::move(m));
	loop.post([this, p] { deliver(std::move(*p)); });
}

// ---------------------------------------------------------------- sending

void Endpoint::send(int to, Msg &&m)
{
	carry(m);
	if (to == id) {
		self(std::move(m));
		return;
	}
	Peer &p = peers[to];
	switch (conn_send(p.st, p.since, now_ns(), CONNECT_S)) {
	case ConnSend::LOSE:
		counts.lost++;
		return;
	case ConnSend::CONNECT: {
		std::string a;
		int pt;
		if (!where(to, a, pt)) {
			counts.lost++;
			return;
		}
		p.st = ConnState::CONNECTING;
		enqueue(p, std::move(m));
		tasks.spawn(sender(to, a, pt));
		return;
	}
	case ConnSend::QUEUE:
	case ConnSend::WRITE:
		if (!p.q.empty() && queued + sizeof(MsgHeader) + m.data.size() > OUT_BUDGET) {
			counts.lost++;
			return;
		}
		enqueue(p, std::move(m));
		loop.notify(p.more);
		return;
	}
}

void Endpoint::enqueue(Peer &p, Msg &&m)
{
	m.h.bytes = m.data.size();
	const size_t b = sizeof(MsgHeader) + m.data.size();
	counts.out_tcp++;
	counts.out_bytes += b;
	queued += b;
	p.q.push_back(std::move(m));
}

// what the peer's connection held: lost
void Endpoint::lose(Peer &p)
{
	counts.lost += p.q.size();
	for (const Msg &m : p.q)
		queued -= sizeof(MsgHeader) + m.data.size();
	p.q.clear();
	p.off = 0;
}

// as much of the queue as the socket takes now: false if the connection broke
bool Endpoint::write_some(Peer &p, int fd)
{
	constexpr int IOV = 64;
	while (!p.q.empty()) {
		iovec iov[IOV];
		int n = 0;
		size_t skip = p.off;	// in the first message
		for (auto it = p.q.begin(); it != p.q.end() && n + 2 <= IOV; ++it) {
			if (skip < sizeof(MsgHeader)) {
				iov[n++] = { (char *)&it->h + skip, sizeof(MsgHeader) - skip };
				skip = 0;
			} else
				skip -= sizeof(MsgHeader);
			if (it->data.size() > skip)
				iov[n++] = { it->data.data() + skip, it->data.size() - skip };
			skip = 0;
		}
		msghdr mh{};
		mh.msg_iov = iov;
		mh.msg_iovlen = (size_t)n;
		const ssize_t w = sendmsg(fd, &mh, MSG_NOSIGNAL | MSG_DONTWAIT);
		if (w < 0) {
			if (errno == EINTR)
				continue;
			return errno == EAGAIN || errno == EWOULDBLOCK;
		}
		for (size_t left = (size_t)w; left;) {
			const Msg &m = p.q.front();
			const size_t whole = sizeof(MsgHeader) + m.data.size(), rest = whole - p.off;
			if (left < rest) {
				p.off += left;
				break;
			}
			left -= rest;
			queued -= whole;
			p.q.pop_front();
			p.off = 0;
		}
	}
	return true;
}

// The connection to one peer, for its life: made (or given up), then written whenever there is something to
// write, until it breaks or the peer ends it. The peer's state goes as World::Conn's.
Task Endpoint::sender(int to, std::string ip_, int port_)
{
	Peer &p = peers.at(to);		// a map's: stays where it is
	Owned s(loop);
	const uint64_t give_up = now_ns() + ns_of(CONNECT_S);
	for (;;) {
		int err = 0;
		const int fd = connect_begin(ip_, port_, err);
		if (fd >= 0) {
			s.reset(fd);
			if (err == EINPROGRESS) {
				const bool over = co_await loop.wait({ .writable = fd, .until = give_up });
				err = over ? connect_error(fd) : ETIMEDOUT;
			}
			if (!err)
				break;
			s.reset();
		}
		if (now_ns() >= give_up) {	// given up: what it was given is lost
			lose(p);
			p.st = ConnState::DEAD;
			p.since = now_ns();
			co_return;
		}
		co_await loop.wait({ .until = std::min(give_up, now_ns() + ns_of(CONNECT_RETRY_S)) });
	}
	p.st = ConnState::UP;
	for (;;) {
		if (!write_some(p, s.fd))
			break;
		const bool idle = p.q.empty();
		co_await loop.wait({ .readable = s.fd, .writable = idle ? -1 : s.fd, .event = idle ? &p.more : nullptr });
		if (gone(s.fd))
			break;
	}
	lose(p);
	p.st = ConnState::RESET;
}

// ---------------------------------------------------------------- receiving

Task Endpoint::acceptor()
{
	for (;;) {
		const int fd = accept4(lfd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
		if (fd >= 0) {
			tune(fd);
			tasks.spawn(reader(fd));
			continue;
		}
		if (errno == EAGAIN || errno == EWOULDBLOCK) {
			co_await loop.wait({ .readable = lfd });
			continue;
		}
		if (errno == EMFILE || errno == ENFILE || errno == ENOBUFS || errno == ENOMEM) {
			// none left: what waits stays in the backlog until some are closed
			const uint64_t t = now_ns();
			if (!full_logged || t - full_logged > 10000000000ULL) {
				full_logged = t;
				log((id < plan.lay.N ? "node " : "client ") + std::to_string(id) +
				    ": cannot take a connection: " + strerror(errno));
			}
			co_await loop.wait({ .until = t + FULL_WAIT_NS });
		}
		// else a connection gone before it was taken, a signal: the next
	}
}

// A connection from a peer: its messages handled as they are read, at most READ_BUDGET bytes a turn
Task Endpoint::reader(int fd)
{
	Owned s(loop, fd);
	struct Counted {
		size_t &n;
		explicit Counted(size_t &k) : n(k) { n++; }
		~Counted() { n--; }
	} counted(readers);
	std::vector<char> st(STAGE);
	size_t lo = 0, hi = 0, got = 0, taken = 0;	// staged [lo, hi); of the message's data, got
	bool body = false;				// its header read
	Msg m;
	for (;;) {
		for (;;) {	// the messages staged
			if (!body) {
				if (hi - lo < sizeof(MsgHeader))
					break;
				memcpy(&m.h, st.data() + lo, sizeof(MsgHeader));
				lo += sizeof(MsgHeader);
				if (m.h.magic != MSG_MAGIC || m.h.version != MSG_VERSION || m.h.bytes > MAX_MSG)
					co_return;	// not a message of this version: the connection ends
				m.data.resize(m.h.bytes);
				got = 0;
				body = true;
			}
			const size_t k = std::min(hi - lo, (size_t)m.h.bytes - got);
			if (k)
				memcpy(m.data.data() + got, st.data() + lo, k);
			lo += k;
			got += k;
			if (got < m.h.bytes)
				break;
			body = false;
			counts.in_tcp++;
			counts.in_bytes += sizeof(MsgHeader) + m.data.size();
			learn(m, nullptr, 0);
			deliver(std::move(m));
			m = Msg();
		}
		if (lo == hi)
			lo = hi = 0;
		else if (lo) {
			memmove(st.data(), st.data() + lo, hi - lo);
			hi -= lo;
			lo = 0;
		}
		if (taken >= READ_BUDGET) {	// the others' turn
			taken = 0;
			co_await loop.wait({ .yield = true });
		}
		ssize_t r;
		if (body && m.h.bytes - got >= STAGE) {	// a long rest of a message (nothing staged): straight in
			r = read(fd, m.data.data() + got, m.h.bytes - got);
			if (r > 0)
				got += (size_t)r;
		} else {
			r = read(fd, st.data() + hi, st.size() - hi);
			if (r > 0)
				hi += (size_t)r;
		}
		if (r > 0) {
			taken += (size_t)r;
			continue;
		}
		if (r == 0)	// the peer closed it
			co_return;
		if (errno == EINTR)
			continue;
		if (errno != EAGAIN && errno != EWOULDBLOCK)
			co_return;
		taken = 0;
		co_await loop.wait({ .readable = fd });
	}
}

// Datagrams from the process's UDP socket, or from its stage's multicast (mc: until join_group closes the
// socket, gen then not mc_gen any more)
Task Endpoint::datagrams(int fd, bool mc, uint32_t gen)
{
	Msg m;
	std::string a;
	int pt = 0;
	for (;;) {
		int k = 0;
		for (; k < DATAGRAM_BUDGET; k++) {
			const int r = udp_recv(fd, m, a, pt);
			if (r == 0)
				break;
			if (r < 0)
				continue;
			if (mc) {
				if (m.h.src == id)	// its own, looped back
					continue;
				counts.in_mc++;
			} else {
				learn(m, &a, pt);
				counts.in_udp++;
			}
			counts.in_bytes += sizeof(MsgHeader) + m.data.size();
			deliver(std::move(m));
			m = Msg();
			if (mc && gen != mc_gen)	// closed meanwhile
				co_return;
		}
		co_await loop.wait({ .readable = k < DATAGRAM_BUDGET ? fd : -1, .yield = k == DATAGRAM_BUDGET });
		if (mc && gen != mc_gen)
			co_return;
	}
}

void Endpoint::datagram(int to, Msg &&m)
{
	carry(m);
	if (sizeof(MsgHeader) + m.data.size() > MAX_DATAGRAM) {
		send(to, std::move(m));
		return;
	}
	if (to == id) {
		self(std::move(m));
		return;
	}
	std::string a;
	int pt;
	if (!where(to, a, pt)) {
		counts.lost++;
		return;
	}
	counts.out_udp++;
	counts.out_bytes += sizeof(MsgHeader) + m.data.size();
	udp_send(udp, a, pt, m);
}

void Endpoint::multicast(Msg &&m)
{
	if (stage < 0 || sizeof(MsgHeader) + m.data.size() > MAX_DATAGRAM) {	// not on a stage yet; too large
		counts.lost++;
		return;
	}
	counts.out_mc++;
	counts.out_bytes += sizeof(MsgHeader) + m.data.size();
	udp_send(udp, multicast_group(stage), plan.multicast_port, m);
}

void Endpoint::join_group(int g)
{
	if (plan.multicast_port <= 0 || g == stage)
		return;
	mc_gen++;
	if (mc_rx >= 0) {
		loop.remove(mc_rx);
		close(mc_rx);
		mc_rx = -1;
	}
	stage = g;
	if (g >= 0) {
		mc_rx = multicast_rx(multicast_group(g), plan.multicast_port, ip);
		loop.add(mc_rx);
		tasks.spawn(datagrams(mc_rx, true, mc_gen));
	}
}
