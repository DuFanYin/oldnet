#include "planning/sockets.h"

#include <format>

#include "common/numbers.h"
#include "protocol/exchange/holders.h"
#include "protocol/transport/datagram.h"

namespace planning {

int64_t max_messages_at_once(const protocol::Settings &settings, const protocol::Layout &layout)
{
	constexpr int64_t age_nodes = protocol::max_age_nodes;
	const int64_t P = layout.P, G = layout.G, nodes_per_shard = (layout.N + layout.S - 1) / layout.S,
		      columns = (layout.N + age_nodes - 1) / age_nodes, requesters = settings.max_requesters;
	const int64_t max_providers = protocol::make_group_config(settings, {}).link.max_providers();
	return 2 * (2 * (2 * P - 1) + (G - 1)) + (protocol::Holders::max_candidates_looked_at + 2 * max_providers - 1) +
		2 * (nodes_per_shard - 1) + (max_gossip_partners * (1 + columns) + 2 * columns) + 2 * requesters;
}

UdpBuffers udp_room(const device::NetworkSpec &network, const protocol::Settings &settings,
	const protocol::Layout &layout, const device::SocketLimits &limits)
{
	const int64_t messages = max_messages_at_once(settings, layout);
	auto datagrams_of = [&](double mbit) {
		return static_cast<int64_t>(mbit * 1e3 / 8 * 2 * settings.tick_ms / device::min_mtu) + 1 + messages;
	};
	return udp_buffers(datagrams_of(network.down_mbit), datagrams_of(network.up_mbit), limits);
}

std::string buffer_refusal(const char *what, int64_t asked, int64_t limit, const char *name)
{
	if (limit <= 0 || asked <= limit)
		return "";
	return std::format("{} asks {} bytes, more than the device's net.core.{}, {} (the plan's socket_max)", what,
		asked, name, limit);
}

std::string buffers_refusal(const UdpBuffers &buffers)
{
	const device::SocketLimits &limits = buffers.limits;
	for (const std::string &why : { buffer_refusal("a UDP socket's receive buffer", buffers.receive_bytes / 2,
						limits.max_receive_bytes, "rmem_max"),
		     buffer_refusal(
			     "a UDP socket's send buffer", buffers.send_bytes / 2, limits.max_send_bytes, "wmem_max") })
		if (!why.empty())
			return why;
	return "";
}

uint64_t network_bound(const UdpBuffers &udp)
{
	// The runtime holds the datagrams until the core has sent them: at most what leaves at once.
	const int64_t held_bytes = udp.send_bytes;
	return common::narrow<uint64_t>(udp.receive_bytes + udp.send_bytes + held_bytes);
}

}  // namespace planning
