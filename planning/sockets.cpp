#include "planning/sockets.h"

#include "protocol/exchange/holders.h"
#include "protocol/transport/datagram.h"

#include <format>

namespace planning {

int64_t talk_at_once(const device::NetworkSpec &net, const protocol::Settings &s, const protocol::Layout &l)
{
	const int64_t P = l.P, G = l.G, k = (l.N + l.S - 1) / l.S, columns = (l.N + (int64_t)protocol::ago_most - 1) / (int64_t)protocol::ago_most;
	const int64_t givers = protocol::Link{ .up_mbit = net.up_mbit, .down_mbit = net.down_mbit }.givers_at_once();
	return 2 * (2 * (2 * P - 1) + (G - 1)) + (protocol::Holders::near_most + 2 * givers - 1) + 2 * (k - 1) + (meetings_most * (1 + columns) + 2 * columns) +
	       2 * s.requesters_heard;
}
UdpBuffers udp_room(const device::NetworkSpec &net, const protocol::Settings &s, const protocol::Layout &l, const device::SocketLimits &max)
{
	const int64_t talk = talk_at_once(net, s, l);
	auto of = [&](double mbit) { return (int64_t)(mbit * 1e3 / 8 * 2 * s.tick_ms / device::min_mtu) + 1 + talk; };
	return udp_buffers(of(net.down_mbit), of(net.up_mbit), max);
}

// what one buffer asks of the device's limit (the kernel doubles it): "" if it fits, else why not
std::string buf_over(const char *what, int64_t asked, int64_t limit, const char *name)
{
	if (limit <= 0 || asked <= limit)
		return "";
	return std::format("{} asks {} bytes, more than the device's net.core.{}, {} (the plan's socket_max)", what,
		    asked, name, limit);
}

std::string bufs_over(const UdpBuffers &b)
{
	const device::SocketLimits &m = b.max;
	for (const std::string &why : { buf_over("a UDP socket's receive buffer", b.in / 2, m.rmem, "rmem_max"),
					 buf_over("a UDP socket's send buffer", b.out / 2, m.wmem, "wmem_max") })
		if (!why.empty())
			return why;
	return "";
}

uint64_t network_bound(const UdpBuffers &udp)
{
	uint64_t b = (uint64_t)(udp.in + udp.out);	// the UDP socket's, as the kernel counts them
	b += (uint64_t)udp.out;	// the datagrams held until the core has sent them (the runtime's endpoint): what goes at once, at most
	return b;
}

}	// namespace planning
