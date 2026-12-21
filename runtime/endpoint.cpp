#include "runtime/endpoint.h"

#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <format>
#include <stdexcept>

#include "protocol/relay.h"
#include "runtime/log.h"

using namespace device;
using namespace protocol;

namespace runtime {

// One endpoint the process hosts: its socket, its way out, its counts, and the datagrams it holds until the device's
// core has sent them (out)
struct Endpoint::Port final : NodeNetwork {
	Port(Endpoint &e, int id) : e(e), id(id) {}
	Endpoint &e;
	const int id;
	int fd = -1;
	Counts counts;
	struct HeldOut {
		uint64_t at;
		sockaddr_in to;
		std::vector<char> bytes;	// the header, then the data
	};
	std::deque<HeldOut> held_out;
	size_t held_bytes = 0;
	bool release_set = false;		// release() is to run

	void datagram(int to, Msg &&m) override;
	void pieces_to(int to, const PieceRun &r) override;
	void wake_at(uint64_t t) override;
	void log(const std::string &line) override { log_line(line); }
};

Endpoint::Endpoint(const RunPlan &p, std::vector<At> at, Loop &l, HostDevice &dev, const UdpBuffers &bufs)
	: plan(p), loop(l), device(dev), tasks(l)
{
	plan_at.resize((size_t)(2 * p.layout.N));
	for (int x = 0; x < 2 * p.layout.N; x++) {
		std::string a;
		int pt;
		if (!plan_address(p, x, a, pt) || !udp_addr(a, pt, plan_at[(size_t)x]))
			plan_at[(size_t)x] = {};
	}
	for (const At &a : at) {
		auto q = std::make_unique<Port>(*this, a.id);
		q->fd = udp_bind(a.ip, a.port, bufs);
		if (device.charged())	// what comes is charged from when it came (hand)
			stamp_arrivals(q->fd);
		loop.add(q->fd);
		ports.push_back(std::move(q));
	}
}

Endpoint::~Endpoint()
{
	tasks.clear();
	for (auto &q : ports)
		if (q->fd >= 0) {
			loop.remove(q->fd);
			close(q->fd);
		}
}

NodeNetwork &Endpoint::way_out(int id)
{
	return port(id);
}

Endpoint::Port &Endpoint::port(int id) const
{
	if (Port *q = on_device(id))
		return *q;
	throw std::logic_error(std::format("endpoint {} is not one this process hosts", id));
}

Endpoint::Port *Endpoint::on_device(int to) const
{
	for (const auto &q : ports)
		if (q->id == to)
			return q.get();
	return nullptr;
}

void Endpoint::start(std::function<void(int, Msg &&)> d, std::function<void()> w)
{
	deliver = std::move(d);
	wake = std::move(w);
	for (auto &q : ports)
		tasks.spawn(datagrams(*q));
}

const Endpoint::Counts &Endpoint::counts(int id) const
{
	return port(id).counts;
}

std::string Endpoint::counts_line(int id) const
{
	CountsLine l("net");
	l.add(counts(id));
	return l.s;
}

size_t Endpoint::held_out_bytes() const
{
	size_t n = 0;
	for (const auto &q : ports)
		n += q->held_bytes;
	return n;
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
// node passed on from the requester that carries where that node learnt it is (carry)
void Endpoint::learn(const Msg &m, const sockaddr_in *from)
{
	if (from && plan.layout.is_requester(m.h.src))
		learned[m.h.src] = { ipv4_text(from->sin_addr.s_addr), ntohs(from->sin_port) };
	if (const NetworkAddress at = relay_header(m.h).carried; m.h.type == MsgKind::relay && at.port > 0) {
		const int c = relayed_from(m);
		if (plan.layout.is_requester(c) && !on_device(c))
			learned[c] = { ipv4_text(at.ipv4), at.port };
	}
}

void Endpoint::hand(Port &p, Msg &&m, uint64_t at)
{
	device.take(at, [&] { deliver(p.id, std::move(m)); });
}

// Datagrams from a port's socket, datagram_budget a pass, each read once the core is free (the next stays in its socket
// meanwhile), handed in the order they came, charged from when they came (their kernel stamps: stamp_arrivals). A node's
// datagrams to another come in the order it sent them, and what came after a value from its sender shows it lost
// (protocol/node/delivery/pulling.cpp, made_by_in); a device hands what comes to its core in that order, as the
// simulator does.
LoopTask Endpoint::datagrams(Port &p)
{
	UdpIn in;
	Msg m;	// one for every datagram: what the protocol does not keep of it leaves its buffer to the next
	sockaddr_in a{};
	for (;;) {
		int k = 0;
		bool busy = false;
		for (; k < datagram_budget; k++) {
			if ((busy = !device.free()))
				break;
			const int got = in.recv(p.fd);
			if (got < 0)	// an error: read again
				continue;
			if (got == 0)
				break;
			if (!in.msg(m, a))	// not a message
				continue;
			learn(m, &a);
			p.counts.in_udp++;
			p.counts.in_bytes += sizeof(MsgHeader) + m.data.size();
			hand(p, std::move(m), in.at);
		}
		if (busy)
			co_await loop.wait({ .until = std::max<uint64_t>(device.free_at(), 1) });
		else if (k == datagram_budget)
			co_await loop.wait({ .yield = true });
		else
			co_await loop.wait({ .readable = p.fd });
	}
}

// To the other endpoint of the device: in the loop's next pass, not inside the call that sent it, as it would come, in
// its turn of the core
void Endpoint::Port::datagram(int to, Msg &&m)
{
	e.carry(m);
	if (Port *q = e.on_device(to)) {
		m.h.bytes = (uint32_t)m.data.size();
		e.device.post([this, q, m = std::move(m)]() mutable { e.hand(*q, std::move(m), 0); });
		return;
	}
	sockaddr_in a;
	if (sizeof(MsgHeader) + m.data.size() > max_datagram || !e.where(to, a)) {
		counts.lost++;
		return;
	}
	counts.out_udp++;
	counts.out_bytes += sizeof(MsgHeader) + m.data.size();
	e.out(*this, a, m.h, m.data.data(), m.data.size());
}

// Each datagram of r as datagram sends it, read in place: those that would go otherwise than as a datagram to another
// endpoint (a message passed on, whose sender's address goes with it: carry; to the device's other endpoint) are made
// first and go as datagram sends them
void Endpoint::Port::pieces_to(int to, const PieceRun &r)
{
	if (r.h.type == MsgKind::relay || e.on_device(to)) {
		datagrams_to(to, r.msgs());
		return;
	}
	sockaddr_in a{};
	const bool known = e.where(to, a);
	r.each([&](const MsgHeader &h, const char *p, size_t n) {
		if (!known) {
			counts.lost++;
			return;
		}
		counts.out_udp++;
		counts.out_bytes += sizeof(MsgHeader) + n;
		e.out(*this, a, h, p, n);
	});
}

void Endpoint::Port::wake_at(uint64_t t)
{
	e.loop.at(t, [this] {
		e.device.run([this] {
			if (e.wake)
				e.wake();
		});
	});
}

// A datagram the device's core sends (HostDevice::sent: once the event's work so far and what was charged before it are
// done): it goes once the core has sent it, held until then, in order behind what is held
void Endpoint::out(Port &p, const sockaddr_in &to, const MsgHeader &h, const char *data, size_t bytes)
{
	const uint64_t at = device.sent();
	if (device.charged()) {
		const uint64_t now = device_ns();
		if (!p.held_out.empty() || at > now + release_early) {
			Port::HeldOut x{ at, to, std::vector<char>(sizeof(MsgHeader) + bytes) };
			memcpy(x.bytes.data(), &h, sizeof(MsgHeader));
			if (bytes)
				memcpy(x.bytes.data() + sizeof(MsgHeader), data, bytes);
			p.held_bytes += x.bytes.size();
			device.counts.core_held++;
			device.counts.core_held_most_bytes = std::max<uint64_t>(device.counts.core_held_most_bytes, held_out_bytes());
			p.held_out.push_back(std::move(x));
			if (!p.release_set) {
				p.release_set = true;
				loop.at(at - release_early, [this, &p] { release(p); });
			}
			return;
		}
		if (now > at)	// the core sent it before the loop got to it
			device.left_late(at, now);
	}
	unsent(p, udp_send(p.fd, to, h, data, bytes));
}

void Endpoint::release(Port &p)
{
	p.release_set = false;
	const uint64_t now = device_ns();
	while (!p.held_out.empty() && p.held_out.front().at <= now + release_early) {
		const Port::HeldOut &x = p.held_out.front();
		if (now > x.at)
			device.left_late(x.at, now);
		MsgHeader h;
		memcpy(&h, x.bytes.data(), sizeof(MsgHeader));
		unsent(p, udp_send(p.fd, x.to, h, x.bytes.data() + sizeof(MsgHeader), x.bytes.size() - sizeof(MsgHeader)));
		p.held_bytes -= x.bytes.size();
		p.held_out.pop_front();
	}
	if (!p.held_out.empty()) {
		p.release_set = true;
		loop.at(p.held_out.front().at - release_early, [this, &p] { release(p); });
	}
}

// lost; for want of room, in the send buffer (EAGAIN) or the device's queue (ENOBUFS), as the device's kernel loses it,
// counted so too
void Endpoint::unsent(Port &p, int err)
{
	if (!err)
		return;
	p.counts.lost++;
	p.counts.lost_at_buffer += err == EAGAIN || err == EWOULDBLOCK || err == ENOBUFS;
}

}	// namespace runtime
