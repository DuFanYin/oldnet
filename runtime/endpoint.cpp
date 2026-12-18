#include "runtime/endpoint.h"

#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>

#include "protocol/relay.h"
#include "runtime/log.h"

using namespace device;
using namespace protocol;

namespace runtime {

namespace {

constexpr uint64_t max_msg = 1u << 30;		// data of a message, at most: more is not a message
constexpr uint64_t full_wait_ns = 100000000;	// no descriptors left: connections taken again after this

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

// What came on an outgoing connection: the peer writes nothing on it but ask_end_byte (Endpoint::ask_end), so what
// comes is that or its end. ASKED, even if its end came too: the peer is there, and asked (it ends one asked that
// is not ended in time); CLOSED: ended or broken without asking, the peer's process taken as stopped
enum class Heard { nothing, asked, closed };
Heard heard(int fd)
{
	unsigned char b[256];
	bool asked = false;
	for (;;) {
		const ssize_t r = recv(fd, b, sizeof(b), MSG_DONTWAIT);
		if (r > 0) {
			asked = asked || memchr(b, Endpoint::ask_end_byte, (size_t)r);
			continue;
		}
		if (r < 0 && errno == EINTR)
			continue;
		const bool ended = r == 0 || (errno != EAGAIN && errno != EWOULDBLOCK);
		return asked ? Heard::asked : ended ? Heard::closed : Heard::nothing;
	}
}

} // namespace

Endpoint::Endpoint(const RunPlan &p, int id_, const std::string &ip_, int port_, Loop &l, std::function<void(Msg &&)> d)
	: own_device(std::make_unique<HostDevice>(l, CoreCosts{})), device(*own_device), bufs(udp_bufs(p.layout, p.link, p.set, 0, 0, 0)),
	  plan(p), id(id_), ip(ip_), port(port_), loop(l), deliver(std::move(d)), tasks(l)
{
	resolve();
}

Endpoint::Endpoint(const RunPlan &p, int id_, const std::string &ip_, int port_, Loop &l, HostDevice &dev,
		   std::function<void(Msg &&)> d)
	: device(dev), bufs(udp_bufs(p.layout, p.link, p.set, 0, 0, 0)), plan(p), id(id_), ip(ip_), port(port_), loop(l),
	  deliver(std::move(d)), tasks(l)
{
	resolve();
}

void Endpoint::resolve()
{
	device.endpoints.push_back(this);
	const RunPlan &p = plan;
	bufs.max = p.dev.sock;	// the device's limits, a requester's too
	plan_at.resize((size_t)(2 * p.layout.N));
	for (int x = 0; x < 2 * p.layout.N; x++) {
		std::string a;
		int pt;
		if (!plan_address(p, x, a, pt) || !udp_addr(a, pt, plan_at[(size_t)x]))
			plan_at[(size_t)x] = {};
	}
	if (p.multicast_port > 0) {
		group_at.resize((size_t)std::max(p.layout.G, 0));
		for (int g = 0; g < p.layout.G; g++)
			if (!udp_addr(multicast_group(g), p.multicast_port, group_at[(size_t)g]))
				group_at[(size_t)g] = {};
	}
}

Endpoint::~Endpoint()
{
	std::erase(device.endpoints, this);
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
	udp = udp_bind(ip, port, bufs);
	// what comes is charged from when it came (hand), and handed in the order it came, the multicast's with it
	// (datagrams)
	if (device.charged() || plan.multicast_port > 0)
		stamp_arrivals(udp);
	loop.add(udp);
	if (plan.multicast_port > 0)
		multicast_setup(udp, ip, plan.multicast_ttl, plan.multicast_loop);
	tasks.spawn(acceptor());
	tasks.spawn(datagrams());
}

void Endpoint::log(const std::string &line)
{
	log_line(line);
}

std::string Endpoint::counts_line() const
{
	CountsLine l("net");
	l.add(counts);
	l.put("connections_out", connections_out());
	l.put("connections_in", connections_in());
	return l.s;
}

size_t Endpoint::connections_out() const
{
	size_t n = 0;
	for (const auto &[k, p] : conns)
		n += (p.state == ConnState::connecting || p.state == ConnState::up) && !p.end;
	return n;
}

bool Endpoint::where(int to, std::string &ip_, int &port_) const
{
	if (plan_address(plan, to, ip_, port_))
		return true;
	auto it = learned.find(to);
	if (it == learned.end())
		return false;
	ip_ = it->second.first;
	port_ = it->second.second;
	return true;
}

bool Endpoint::where(int to, sockaddr_in &a) const
{
	if (to >= 0 && to < (int)plan_at.size()) {
		a = plan_at[(size_t)to];
		return a.sin_family == AF_INET;
	}
	auto it = learned.find(to);	// a requester's: few datagrams
	return it != learned.end() && udp_addr(it->second.first, it->second.second, a);
}

// A message this process passes on from a requester (MsgKind::relay) carries where the requester is, if it learnt it (learn),
// and nothing else does: the node it goes to learns it too
void Endpoint::carry(Msg &m) const
{
	if (m.h.type != MsgKind::relay)
		return;
	RelayHeader r = relay_header(m.h);
	auto it = learned.find(relayed_from(m));
	r.carried = it == learned.end() ? NetworkAddress{} : NetworkAddress{ it->second.second, ipv4_bits(it->second.first) };
	encode(m.h, r);
}

// A requester's address, from a message that came: a datagram from the requester (from: where it came from; a node
// passes a requester's messages on as its own, so a datagram from a node says nothing of a requester), or a message a
// node passed on from the requester that carries where that node learnt it is (carry), by datagram or connection
void Endpoint::learn(const Msg &m, const sockaddr_in *from)
{
	if (from && plan.layout.is_requester(m.h.src))
		learned[m.h.src] = { ipv4_text(from->sin_addr.s_addr), ntohs(from->sin_port) };
	if (const NetworkAddress at = relay_header(m.h).carried; m.h.type == MsgKind::relay && at.port > 0) {
		const int c = relayed_from(m);
		if (plan.layout.is_requester(c) && c != id)
			learned[c] = { ipv4_text(at.ipv4), at.port };
	}
}

// to itself: handled in the loop's next pass, not inside the call that sent it; as it would come, in its turn of the core
void Endpoint::self(Msg &&m)
{
	m.h.bytes = m.data.size();
	auto p = std::make_shared<Msg>(std::move(m));
	loop.post([this, p] { device.run([this, p] { hand(std::move(*p), 0); }); });
}

Endpoint *Endpoint::on_device(int to) const
{
	for (Endpoint *e : device.endpoints)
		if (e->id == to)
			return e;
	return nullptr;
}

void Endpoint::hand(Msg &&m, uint64_t at)
{
	device.take(at, [&] { deliver(std::move(m)); });
}

// ---------------------------------------------------------------- sending

void Endpoint::send(int to, Msg &&m)
{
	carry(m);
	if (Endpoint *e = on_device(to)) {
		e->self(std::move(m));
		return;
	}
	Conn &p = conns[to];
	const size_t b = sizeof(MsgHeader) + m.data.size();
	// out_budget: beyond it, a small message to a peer with nothing waiting, or any one when nothing waits
	const bool fits = queued == 0 || queued + b <= out_budget || (p.q.empty() && b <= out_small);
	switch (conn_send(p.state, p.since, device_ns(), connect_timeout_s)) {
	case ConnSend::lose:
		counts.lost++;
		return;
	case ConnSend::connect: {
		std::string a;
		int pt;
		const bool room = !capped() || connections_out() < conn_max || make_room(to);
		if (!fits || !where(to, a, pt) || !room) {
			counts.lost++;
			counts.lost_at_cap += fits && !room;
			return;
		}
		p.state = ConnState::connecting;
		enqueue(p, std::move(m));
		tasks.spawn(sender(to, a, pt));
		return;
	}
	case ConnSend::queue:
	case ConnSend::write:
		if (!fits) {
			counts.lost++;
			return;
		}
		enqueue(p, std::move(m));
		loop.notify(p.more);
		return;
	}
}

// conn_max: the connection out idle longest (UP, nothing waiting) ends; false if every one is busy
bool Endpoint::make_room(int to)
{
	Conn *idle = nullptr;
	for (auto &[k, p] : conns)
		if (k != to && p.state == ConnState::up && p.q.empty() && !p.end && (!idle || p.used < idle->used))
			idle = &p;
	if (!idle)
		return false;
	idle->end = true;
	loop.notify(idle->more);
	return true;
}

void Endpoint::enqueue(Conn &p, Msg &&m)
{
	m.h.bytes = m.data.size();
	const size_t b = sizeof(MsgHeader) + m.data.size();
	counts.out_tcp++;
	counts.out_bytes += b;
	const uint64_t go = to_link(m.data.size(), false);	// the core charged as it is queued
	p.go.push_back(plan.pace_link ? go : 0);
	queued += b;
	p.q.push_back(std::move(m));
	p.used = device_ns();
	p.end = false;
}

// what the peer's connection held: lost
void Endpoint::lose(Conn &p)
{
	counts.lost += p.q.size();
	for (const Msg &m : p.q)
		queued -= sizeof(MsgHeader) + m.data.size();
	p.q.clear();
	p.go.clear();
	p.off = 0;
}

// as much of the queue as the socket takes now, or with begun_only of the message begun alone, to its end (asked to
// end: the connection carries it whole, and nothing more): false if the connection broke. Pacing the link up, a
// message not begun is written only once its time on the link has come (Conn::go, release_early early at most).
bool Endpoint::write_some(Conn &p, int fd, bool begun_only)
{
	constexpr int iov_most = 64;
	for (;;) {
		size_t due = p.off > 0 ? 1 : 0;		// the messages to write now: the one begun, and those whose time has come
		if (!begun_only)
			for (const uint64_t by = device_ns() + release_early; due < p.q.size() && p.go[due] <= by;)
				due++;
		if (due == 0)
			break;
		iovec iov[iov_most];
		int n = 0;
		size_t skip = p.off;	// in the first message
		size_t i = 0;
		for (auto it = p.q.begin(); i < due && n + 2 <= iov_most; ++it, ++i) {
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
			p.go.pop_front();
			p.off = 0;
		}
	}
	return true;
}

// The connection to one peer, for its life: made (or given up), then written whenever there is something to
// write, until it breaks or the peer ends it. The peer's state goes as FakeNetwork::FakeConn's. Asked by the peer to end it
// (ask_end_byte), it writes whole the message it has begun, ends it, and makes a new one for what is left, if anything.
LoopTask Endpoint::sender(int to, std::string ip_, int port_)
{
	Conn &p = conns.at(to);		// a map's: stays where it is
	Owned s(loop);
	for (;;) {
		const uint64_t give_up = device_ns() + s_ns(connect_timeout_s);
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
			if (device_ns() >= give_up) {	// given up: what it was given is lost
				lose(p);
				p.state = ConnState::dead;
				p.since = device_ns();
				co_return;
			}
			co_await loop.wait({ .until = std::min(give_up, device_ns() + s_ns(connect_retry_s)) });
		}
		p.state = ConnState::up;
		Heard h = Heard::nothing;
		for (;;) {
			if (!write_some(p, s.fd)) {
				h = Heard::closed;
				break;
			}
			// what is left waits for the socket, or, none of it begun, pacing the link up, for its time on the link
			const bool idle = p.q.empty();
			const uint64_t next = idle || p.off > 0 ? 0 : p.go.front();
			const uint64_t later = next > device_ns() + release_early ? next - release_early : 0;
			co_await loop.wait({ .readable = s.fd, .writable = idle || later ? -1 : s.fd, .event = idle ? &p.more : nullptr,
					     .until = later });
			if (p.end && p.q.empty()) {	// ended to make room (make_room): nothing lost, made again when needed
				p.end = false;
				p.state = ConnState::idle;
				co_return;
			}
			if ((h = heard(s.fd)) != Heard::nothing)
				break;
		}
		if (h == Heard::closed) {
			lose(p);
			p.state = ConnState::reset;
			co_return;
		}
		// asked to end it: the message begun goes whole; if the peer ended it meanwhile, or it takes no more for
		// connect_timeout_s, that one is lost (the next connection begins with a message's start)
		while (p.off > 0) {
			bool ok = write_some(p, s.fd, true);
			if (ok && p.off > 0)
				ok = co_await loop.wait({ .writable = s.fd, .until = device_ns() + s_ns(connect_timeout_s) });
			if (!ok) {
				const Msg &m = p.q.front();
				queued -= sizeof(MsgHeader) + m.data.size();
				p.q.pop_front();
				p.go.pop_front();
				p.off = 0;
				counts.lost++;
			}
		}
		shutdown(s.fd, SHUT_WR);
		s.reset();
		if (p.q.empty()) {
			p.end = false;
			p.state = ConnState::idle;
			co_return;
		}
		p.state = ConnState::connecting;	// what is left goes on a new one
	}
}

// ---------------------------------------------------------------- receiving

LoopTask Endpoint::acceptor()
{
	for (;;) {
		if (capped() && reading.size() >= conn_max) {
			// at the cap: one that comes waits in the backlog while one in that is idle is asked to end. The
			// loop's readiness is edge-triggered, and one may have come while it waited for a reader to go:
			// the backlog is looked at as it is
			pollfd pf{ lfd, POLLIN, 0 };
			if (poll(&pf, 1, 0) > 0) {
				if (!asked_in)
					ask_end();	// none idle (every one in the middle of a message): one will be
				co_await loop.wait({ .event = &slot, .until = device_ns() + s_ns(connect_timeout_s) });
			} else
				co_await loop.wait({ .readable = lfd, .event = &slot, .until = device_ns() + s_ns(connect_timeout_s) });
			continue;
		}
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
			const uint64_t t = device_ns();
			if (!full_logged || t - full_logged > 10000000000ULL) {
				full_logged = t;
				log((plan.layout.is_node(id) ? "node " : plan.layout.is_coordinator(id) ? "coordinator " : "requester ") + std::to_string(id) +
				    ": cannot take a connection: " + strerror(errno));
			}
			co_await loop.wait({ .until = t + full_wait_ns });
		}
		// else a connection gone before it was taken, a signal: the next
	}
}

// A connection from a peer: its messages handled as they are read, at most read_budget bytes a turn
LoopTask Endpoint::reader(int fd)
{
	Owned s(loop, fd);
	struct In {		// the reader's place among the connections in, and the bytes it holds of in_budget
		Endpoint &e;
		int fd;
		size_t held = 0;
		~In()
		{
			e.in_held -= held;
			auto it = e.reading.find(fd);
			if (it != e.reading.end()) {
				e.asked_in -= it->second.asked;
				e.reading.erase(it);
			}
			e.in_room();
			e.loop.notify(e.slot);
		}
	} in{ *this, fd };
	ConnReader &me = reading[fd];
	me.last = device_ns();
	std::vector<char> st(staging_bytes);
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
				if (m.h.magic != msg_magic || m.h.version != msg_version || m.h.bytes > max_msg)
					co_return;	// not a message of this version: the connection ends
				me.mid = true;
				while (in_held > 0 && in_held + m.h.bytes > in_budget) {	// TCP holds its sender back
					me.waiting = true;
					co_await loop.wait({ .event = &me.room });
					me.waiting = false;
				}
				in_held += m.h.bytes;
				in.held = m.h.bytes;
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
			in_held -= in.held;
			in.held = 0;
			me.mid = false;
			me.last = device_ns();
			in_room();
			while (!device.free())	// the protocol takes it once the core is free
				co_await loop.wait({ .until = std::max<uint64_t>(device.free_at(), 1) });
			counts.in_tcp++;
			counts.in_bytes += sizeof(MsgHeader) + m.data.size();
			learn(m, nullptr);
			hand(std::move(m), 0);
			m = Msg();
		}
		if (lo == hi)
			lo = hi = 0;
		else if (lo) {
			memmove(st.data(), st.data() + lo, hi - lo);
			hi -= lo;
			lo = 0;
		}
		if (taken >= read_budget) {	// the others' turn
			taken = 0;
			co_await loop.wait({ .yield = true });
		}
		ssize_t r;
		if (body && m.h.bytes - got >= staging_bytes) {	// a long rest of a message (nothing staged): straight in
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
		if (me.asked && device_ns() >= me.end_by)
			co_return;	// asked to end, and its peer has not: it ends now (its peer stopped)
		co_await loop.wait({ .readable = fd, .event = &me.room, .until = me.asked ? me.end_by : 0 });
	}
}

// conn_max: the connection in idle longest between messages is asked to end (ask_end_byte, the other way: its peer
// writes whole what it has begun, ends it, and goes on with a new one); false if every one is in the middle of a
// message. One that cannot be asked (broken) is ended at once.
bool Endpoint::ask_end()
{
	int fd = -1;
	const ConnReader *idle = nullptr;
	for (const auto &[f, r] : reading)
		if (!r.mid && !r.asked && (!idle || r.last < idle->last)) {
			idle = &r;
			fd = f;
		}
	if (!idle)
		return false;
	ConnReader &r = reading[fd];
	r.asked = true;
	r.end_by = device_ns() + s_ns(connect_timeout_s);
	asked_in++;
	const unsigned char a = ask_end_byte;
	if (::send(fd, &a, 1, MSG_DONTWAIT | MSG_NOSIGNAL) != 1)
		r.end_by = 0;	// its reader ends it at once
	loop.notify(r.room);	// its reader waits until end_by from now on
	return true;
}

// in_budget has room again: the readers waiting for it look
void Endpoint::in_room()
{
	for (auto &[f, r] : reading)
		if (r.waiting)
			loop.notify(r.room);
}

// Datagrams from the process's UDP socket and from its stage's multicast (mc_rx, since join_group), datagram_budget a
// pass, each read once the core is free (the next stays in its socket meanwhile), handed in the order they reached
// this host (their kernel stamps: stamp_arrivals). A node's datagrams to another come in the order it sent them, and
// what came after a value from its sender shows it lost (protocol/node/delivery/pulling.cpp, made_by_in); a device hands what
// comes to its core in that order, as the simulator does. Here a node's datagrams come in two sockets (its partial
// sums' slices to this node, its slice of their sum to the stage): read one socket after the other, a later one was
// taken before an earlier one still in the other socket, and that one pulled as lost. So the first datagram of each
// socket is read (held: out of its socket, a datagram more than its buffer) and the earlier of the two handed. A
// socket found empty is not read again for one held that came before then: none that comes after is earlier.
LoopTask Endpoint::datagrams()
{
	struct Socket {
		UdpIn in;
		bool held = false;	// its first datagram read, not handed yet
		uint64_t empty_at = 0;	// when it was last found empty (0: not since it was opened)
	};
	Socket of[2];	// the UDP socket's, the multicast's
	uint32_t gen = mc_gen;
	Msg m;	// one for every datagram: what the protocol does not keep of it leaves its buffer to the next
	sockaddr_in a{};
	for (;;) {
		int k = 0;
		bool busy = false;
		for (; k < datagram_budget; k++) {
			if (gen != mc_gen) {	// another multicast socket: what was read of the last is lost with it
				of[1].held = false;
				of[1].empty_at = 0;
				gen = mc_gen;
			}
			if ((busy = !device.free()))
				break;
			const int fds[2] = { udp, mc_rx };
			bool failed = false;
			for (int i = 0; i < 2; i++) {
				Socket &s = of[i];
				const Socket &o = of[1 - i];
				if (fds[i] < 0 || s.held || (o.held && o.in.at < s.empty_at))
					continue;
				const uint64_t t = device_ns();
				const int got = s.in.recv(fds[i]);
				s.held = got > 0;
				if (got == 0)
					s.empty_at = t;
				failed = failed || got < 0;
			}
			const int i = of[0].held && (!of[1].held || of[0].in.at <= of[1].in.at) ? 0 : of[1].held ? 1 : -1;
			if (i < 0) {
				if (failed)	// an error: read again
					continue;
				break;
			}
			of[i].held = false;
			if (!of[i].in.msg(m, a))	// not a message
				continue;
			if (i == 1) {
				if (m.h.src == id)	// its own, looped back
					continue;
				counts.in_mc++;
			} else {
				learn(m, &a);
				counts.in_udp++;
			}
			counts.in_bytes += sizeof(MsgHeader) + m.data.size();
			hand(std::move(m), of[i].in.at);
		}
		if (busy)
			co_await loop.wait({ .until = std::max<uint64_t>(device.free_at(), 1) });
		else if (k == datagram_budget)
			co_await loop.wait({ .yield = true });
		else
			co_await loop.wait({ .readable = udp, .readable_too = mc_rx, .event = &group_joined });
	}
}

void Endpoint::datagram(int to, Msg &&m)
{
	carry(m);
	if (sizeof(MsgHeader) + m.data.size() > max_datagram) {
		send(to, std::move(m));
		return;
	}
	if (Endpoint *e = on_device(to)) {
		e->self(std::move(m));
		return;
	}
	sockaddr_in a;
	if (!where(to, a)) {
		counts.lost++;
		return;
	}
	counts.out_udp++;
	counts.out_bytes += sizeof(MsgHeader) + m.data.size();
	out(a, m.h, m.data.data(), m.data.size());
}

void Endpoint::out(const sockaddr_in &to, const MsgHeader &h, const char *data, size_t bytes)
{
	const uint64_t at = to_link(bytes, true);
	if (!at) {	// no room in the send buffer
		counts.lost++;
		counts.lost_at_buffer++;
		return;
	}
	if (device.charged() || plan.pace_link) {
		const uint64_t now = device_ns();
		if (!held_out.empty() || at > now + release_early) {	// in order, behind what is held
			HeldOut x{ at, to, std::vector<char>(sizeof(MsgHeader) + bytes) };
			memcpy(x.bytes.data(), &h, sizeof(MsgHeader));
			if (bytes)
				memcpy(x.bytes.data() + sizeof(MsgHeader), data, bytes);
			held_bytes += x.bytes.size();
			if (device.charged()) {
				device.counts.core_held++;
				device.counts.core_held_most_bytes = std::max<uint64_t>(device.counts.core_held_most_bytes, held_bytes);
			}
			held_out.push_back(std::move(x));
			if (!release_set) {
				release_set = true;
				loop.at(at - release_early, [this] { release(); });
			}
			return;
		}
		if (device.charged() && now > at)	// the core sent it before the loop got to it
			device.left_late(at, now);
	}
	unsent(udp_send(udp, to, h, data, bytes));
}

void Endpoint::release()
{
	release_set = false;
	const uint64_t now = device_ns();
	while (!held_out.empty() && held_out.front().at <= now + release_early) {
		const HeldOut &x = held_out.front();
		if (device.charged() && now > x.at)
			device.left_late(x.at, now);
		MsgHeader h;
		memcpy(&h, x.bytes.data(), sizeof(MsgHeader));
		unsent(udp_send(udp, x.to, h, x.bytes.data() + sizeof(MsgHeader), x.bytes.size() - sizeof(MsgHeader)));
		held_bytes -= x.bytes.size();
		held_out.pop_front();
	}
	if (!held_out.empty()) {
		release_set = true;
		loop.at(held_out.front().at - release_early, [this] { release(); });
	}
}

// Its link up, paced here (pace_link: endpoint.h): the send buffer's datagrams that have left the link by the time this
// one is ready leave it; with no room for this one, it is lost; else it goes on the link once all before it have left
uint64_t Endpoint::to_link(size_t bytes, bool datagram)
{
	const uint64_t ready = device.sent();
	if (!plan.pace_link)
		return ready;
	while (!in_buffer.empty() && in_buffer.front() <= ready)
		in_buffer.pop_front();
	if (datagram && (int64_t)(in_buffer.size() + 1) * datagram_charge > bufs.out)
		return 0;
	const uint64_t go = std::max(ready, device.link_free);
	device.link_free = go + plan.link.ns(bytes);
	if (datagram)
		in_buffer.push_back(device.link_free);
	if (go > ready) {
		counts.link_held++;
		counts.link_wait_most_ns = std::max(counts.link_wait_most_ns, go - ready);
	}
	return go;
}

// lost; for want of room, in the send buffer (EAGAIN) or the device's queue (ENOBUFS), as the device's kernel loses it,
// counted so too
void Endpoint::unsent(int err)
{
	if (!err)
		return;
	counts.lost++;
	counts.lost_at_buffer += err == EAGAIN || err == EWOULDBLOCK || err == ENOBUFS;
}

void Endpoint::wake_at(uint64_t t)
{
	if (on_wake)
		loop.at(t, on_wake);
}

void Endpoint::multicast(Msg &&m, int g)
{
	if (stage < 0 || g < 0 || g >= plan.layout.G || sizeof(MsgHeader) + m.data.size() > max_datagram) {	// not on a stage
		counts.lost++;									// yet; too large
		return;
	}
	counts.out_mc++;
	counts.out_bytes += sizeof(MsgHeader) + m.data.size();
	if ((size_t)g < group_at.size() && group_at[(size_t)g].sin_family == AF_INET)
		out(group_at[(size_t)g], m.h, m.data.data(), m.data.size());
}

// Each datagram of r as datagram sends it, read in place: those that would go otherwise than as a datagram to another
// (a message passed on, whose sender's address goes with it: carry; one too large: by TCP; to itself) are made first
// and go as datagram sends them
void Endpoint::pieces_to(int to, const PieceRun &r)
{
	bool plain = r.h.type != MsgKind::relay && !on_device(to);
	r.each([&](const MsgHeader &, const char *, size_t n) { plain = plain && sizeof(MsgHeader) + n <= max_datagram; });
	if (!plain) {
		datagrams_to(to, r.msgs());
		return;
	}
	sockaddr_in a{};
	const bool known = where(to, a);
	r.each([&](const MsgHeader &h, const char *p, size_t n) {
		if (!known) {
			counts.lost++;
			return;
		}
		counts.out_udp++;
		counts.out_bytes += sizeof(MsgHeader) + n;
		out(a, h, p, n);
	});
}

// each datagram of r as multicast sends it, read in place
void Endpoint::pieces_multicast(const PieceRun &r, int g)
{
	const bool known = (size_t)g < group_at.size() && group_at[(size_t)g].sin_family == AF_INET;
	r.each([&](const MsgHeader &h, const char *p, size_t n) {
		if (stage < 0 || g < 0 || g >= plan.layout.G || sizeof(MsgHeader) + n > max_datagram) {
			counts.lost++;
			return;
		}
		counts.out_mc++;
		counts.out_bytes += sizeof(MsgHeader) + n;
		if (known)
			out(group_at[(size_t)g], h, p, n);
	});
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
		mc_rx = multicast_rx(multicast_group(g), plan.multicast_port, ip, bufs);
		stamp_arrivals(mc_rx);	// handed in the order it came, with what comes to the UDP socket (datagrams)
		loop.add(mc_rx);
	}
	loop.notify(group_joined);
}

}	// namespace runtime
