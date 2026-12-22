#include "planning/sockets.h"

#include <format>

namespace planning {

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

uint64_t network_bound(const UdpBuffers &udp, const protocol::Settings &set)
{
	uint64_t b = (uint64_t)(udp.in + udp.out);	// the UDP socket's, as the kernel counts them
	b += (uint64_t)udp.out;	// the datagrams held until the core has sent them (the runtime's endpoint): what goes at once, at most
	b += 4 * (uint64_t)set.range_kb * 1024;	// a shard's ranges pulled: two coming, two waiting to be written
	return b;
}

}	// namespace planning
