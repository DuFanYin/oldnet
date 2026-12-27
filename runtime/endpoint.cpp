#include "runtime/endpoint.h"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <format>
#include <optional>

#include "common/line.h"
#include "protocol/transport/datagram.h"

using namespace device;
using namespace protocol;

namespace runtime {

namespace {

// an IPv4 socket address as one key: its address, then its port
uint64_t key_of(const sockaddr_in &a) { return (uint64_t)a.sin_addr.s_addr << 16 | ntohs(a.sin_port); }

}  // namespace

Endpoint::Endpoint(const RunPlan &p, At at, Loop &l, EventGate &g, const planning::UdpBuffers &bufs)
	: plan(p),
	  id(at.id),
	  group(protocol::make_group_id(
		  p.layout, protocol::make_group_config(p.set, p.shape), protocol::make_timing(p.set))),
	  loop(l),
	  gate(g),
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
	fd = udp_bind(at.ip, at.port, bufs);
	stamp_arrivals(fd);  // the gate is told when each datagram came
	loop.add(fd);
}

Endpoint::~Endpoint()
{
	tasks.clear();
	if (fd >= 0) {
		loop.remove(fd);
		close(fd);
	}
}

void Endpoint::start(std::function<void(int, std::vector<char> &&)> d)
{
	deliver = std::move(d);
	tasks.spawn(datagrams());
}

std::string Endpoint::counts_line() const { return device::Line("counts net").add(counts_).str(); }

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
	if (!plan.layout.is_requester(from) || from == id)
		return -1;
	learned[from] = a;
	return from;
}

// Datagrams from the socket, datagram_budget a pass, handed on in the order they came. Each is read once the gate is
// open: the next one stays in its socket meanwhile.
LoopTask Endpoint::datagrams()
{
	UdpIn in;
	sockaddr_in a{};
	for (;;) {
		// Only a socket that said it is empty may be waited for: it tells of what comes, not of what is there.
		bool empty = false;
		int reads = 0;
		for (; !empty && reads < datagram_budget && gate.is_open(); reads++) {
			const int got = in.recv(fd);
			empty = got == 0;
			if (got <= 0)  // (below 0, an error: read again)
				continue;
			std::vector<char> bytes;
			if (!in.bytes(bytes, a))  // longer than a datagram of the protocol
				continue;
			const int from = sender(bytes, a);
			if (from < 0) {
				counts_.in_unknown++;
				continue;
			}
			counts_.in_udp++;
			counts_.in_bytes += bytes.size();
			gate.take_datagram(in.at, [&] { deliver(from, std::move(bytes)); });
		}
		if (empty)
			co_await loop.wait({ .readable = fd });
		else if (reads == datagram_budget)
			co_await loop.wait({ .yield = true });
		else  // the gate closed
			co_await loop.wait({ .until = std::max<uint64_t>(gate.opens_at(), 1) });
	}
}

void Endpoint::send(int to, std::vector<char> &&bytes)
{
	sockaddr_in a;
	if (to == id || bytes.size() > max_datagram || !where(to, a)) {
		counts_.lost++;
		return;
	}
	counts_.out_udp++;
	counts_.out_bytes += bytes.size();
	const int error = udp_send(fd, a, bytes.data(), bytes.size());
	counts_.lost += error != 0;
	// for want of room, in the send buffer (EAGAIN) or the device's queue (ENOBUFS)
	counts_.lost_at_buffer += error == EAGAIN || error == EWOULDBLOCK || error == ENOBUFS;
}

}  // namespace runtime
