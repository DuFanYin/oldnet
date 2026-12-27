#include "runtime/endpoint.h"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <format>
#include <optional>
#include <stdexcept>

#include "common/line.h"
#include "protocol/transport/datagram.h"

using namespace device;
using namespace protocol;

namespace runtime {

namespace {

// an IPv4 socket address as one key: its address, then its port
uint64_t key_of(const sockaddr_in &a) { return (uint64_t)a.sin_addr.s_addr << 16 | ntohs(a.sin_port); }

}  // namespace

// The endpoint the process hosts: its socket, its way out, its counts, and the datagrams it holds until the device's
// core has sent them (out)
struct Endpoint::Port final : NodeNetwork {
	Port(Endpoint &e, int id)
		: e(e),
		  id(id)
	{
	}
	Endpoint &e;
	const int id;
	int fd = -1;
	Counts counts;
	struct HeldOut {
		uint64_t at;
		sockaddr_in to;
		std::vector<char> bytes;
	};
	std::deque<HeldOut> held_out;
	size_t held_bytes = 0;
	bool release_set = false;  // release() is to run

	void send(int to, std::vector<char> &&bytes) override;
};

Endpoint::Endpoint(const RunPlan &p, At at, Loop &l, HostDevice &dev, const planning::UdpBuffers &bufs)
	: plan(p),
	  group(protocol::make_group_id(
		  p.layout, protocol::make_group_config(p.set, p.shape), protocol::make_timing(p.set))),
	  loop(l),
	  device(dev),
	  port(std::make_unique<Port>(*this, at.id)),
	  tasks(l)
{
	plan_at.resize((size_t)p.layout.N);
	for (int x = 0; x < p.layout.N; x++) {
		std::string a;
		int pt;
		if (!plan_address(p, x, a, pt) || !udp_addr(a, pt, plan_at[(size_t)x]))
			plan_at[(size_t)x] = {};
		else
			node_at[key_of(plan_at[(size_t)x])] = x;
	}
	port->fd = udp_bind(at.ip, at.port, bufs);
	if (device.charged())  // what comes is charged from when it came (datagrams)
		stamp_arrivals(port->fd);
	loop.add(port->fd);
}

Endpoint::~Endpoint()
{
	tasks.clear();
	if (port->fd >= 0) {
		loop.remove(port->fd);
		close(port->fd);
	}
}

NodeNetwork &Endpoint::way_out() { return *port; }

void Endpoint::start(std::function<void(int, std::vector<char> &&)> d)
{
	deliver = std::move(d);
	tasks.spawn(datagrams());
}

const Endpoint::Counts &Endpoint::counts() const { return port->counts; }

std::string Endpoint::counts_line() const { return device::Line("counts net").add(counts()).str(); }

size_t Endpoint::held_out_bytes() const { return port->held_bytes; }

bool Endpoint::where(int to, sockaddr_in &a) const
{
	if (to >= 0 && to < (int)plan_at.size()) {
		a = plan_at[(size_t)to];
		return a.sin_family == AF_INET;
	}
	auto it = learned.find(to);
	if (it == learned.end())
		return false;
	a = it->second;
	return true;
}

// The endpoint a datagram came from: the node at its address; else the requester the datagram says sent it (one that
// tells, or a piece alone), which is at that address from then on (one started again may be elsewhere, or be where
// another was); -1: none it knows
int Endpoint::sender(const std::vector<char> &bytes, const sockaddr_in &a)
{
	if (auto it = node_at.find(key_of(a)); it != node_at.end())
		return it->second;
	int32_t from = no_node;
	if (const std::optional<ReceivedPiece> piece = decode_piece(bytes, group))
		from = piece->sender;
	else if (const std::optional<Datagram> datagram = decode(bytes, group))
		from = datagram->sender;
	if (!plan.layout.is_requester(from) || from == port->id)
		return -1;
	learned[from] = a;
	return from;
}

// Datagrams from the socket, datagram_budget a pass, each read once the core is free (the next stays in its socket
// meanwhile), handed in the order they came, charged from when they came (their kernel stamps: stamp_arrivals), as the
// simulator hands them.
LoopTask Endpoint::datagrams()
{
	Port &p = *port;
	UdpIn in;
	sockaddr_in a{};
	for (;;) {
		int k = 0;
		bool busy = false;
		for (; k < datagram_budget; k++) {
			if ((busy = !device.free()))
				break;
			const int got = in.recv(p.fd);
			if (got < 0)  // an error: read again
				continue;
			if (got == 0)
				break;
			std::vector<char> bytes;
			if (!in.bytes(bytes, a))  // longer than a datagram of the protocol
				continue;
			const int from = sender(bytes, a);
			if (from < 0) {
				p.counts.in_unknown++;
				continue;
			}
			p.counts.in_udp++;
			p.counts.in_bytes += bytes.size();
			device.take(in.at, [&] { deliver(from, std::move(bytes)); });
		}
		if (busy)
			co_await loop.wait({ .until = std::max<uint64_t>(device.free_at(), 1) });
		else if (k == datagram_budget)
			co_await loop.wait({ .yield = true });
		else
			co_await loop.wait({ .readable = p.fd });
	}
}

void Endpoint::Port::send(int to, std::vector<char> &&bytes)
{
	sockaddr_in a;
	if (to == id || bytes.size() > max_datagram || !e.where(to, a)) {
		counts.lost++;
		return;
	}
	counts.out_udp++;
	counts.out_bytes += bytes.size();
	e.out(a, std::move(bytes));
}

// A datagram the device's core sends (HostDevice::sent: once the event's work so far and what was charged before it are
// done): it goes once the core has sent it, held until then, in order behind what is held
void Endpoint::out(const sockaddr_in &to, std::vector<char> &&bytes)
{
	Port &p = *port;
	const uint64_t at = device.sent();
	if (device.charged()) {
		const uint64_t now = device_ns();
		if (!p.held_out.empty() || at > now + release_early) {
			p.held_bytes += bytes.size();
			p.held_out.push_back(Port::HeldOut{ at, to, std::move(bytes) });
			device.counts.core_held++;
			device.counts.core_held_most_bytes =
				std::max<uint64_t>(device.counts.core_held_most_bytes, held_out_bytes());
			if (!p.release_set) {
				p.release_set = true;
				loop.at(at - release_early, [this] { release(); });
			}
			return;
		}
		if (now > at)  // the core sent it before the loop got to it
			device.left_late(at, now);
	}
	unsent(udp_send(p.fd, to, bytes.data(), bytes.size()));
}

void Endpoint::release()
{
	Port &p = *port;
	p.release_set = false;
	const uint64_t now = device_ns();
	while (!p.held_out.empty() && p.held_out.front().at <= now + release_early) {
		const Port::HeldOut &x = p.held_out.front();
		if (now > x.at)
			device.left_late(x.at, now);
		unsent(udp_send(p.fd, x.to, x.bytes.data(), x.bytes.size()));
		p.held_bytes -= x.bytes.size();
		p.held_out.pop_front();
	}
	if (!p.held_out.empty()) {
		p.release_set = true;
		loop.at(p.held_out.front().at - release_early, [this] { release(); });
	}
}

// lost; for want of room, in the send buffer (EAGAIN) or the device's queue (ENOBUFS), as the device's kernel loses it,
// counted so too
void Endpoint::unsent(int err)
{
	if (!err)
		return;
	port->counts.lost++;
	port->counts.lost_at_buffer += err == EAGAIN || err == EWOULDBLOCK || err == ENOBUFS;
}

}  // namespace runtime
