// What a node's UDP sockets ask: the room their buffers keep for what comes and goes at once, an item of a node's
// memory (planning/budget.h), against the device's limits. The runtime asks the kernel for them (runtime/net.h).
#pragma once
#include <cstdint>
#include <string>

#include "device/network.h"
#include "device/spec.h"
#include "protocol/base/settings.h"

namespace planning {

// A UDP socket's buffers, in datagrams: the kernel charges a socket datagram_charge for each datagram of up to about
// 1.7 KB (a piece of a value) and takes the size it is asked for doubled; a datagram that does not fit is lost.
constexpr int64_t datagram_charge = 2304;
struct UdpBuffers {
	int64_t in = 0, out = 0;	// bytes as the kernel counts them (twice what it is asked)
	device::SocketLimits max;				// the device's: no buffer is asked, or forced, beyond them
};
// the buffers that hold that many datagrams at once each way, under the device's limits
inline UdpBuffers udp_buffers(int64_t in_datagrams, int64_t out_datagrams, const device::SocketLimits &max)
{
	return UdpBuffers{ in_datagrams * datagram_charge, out_datagrams * datagram_charge, max };
}
// The room a node's socket keeps, in datagrams, for what comes and goes at once: what its link carries each way in two of
// the protocol's ticks, in datagrams of the least MTU (a node is ticked at least once a tick, and gives its link up a
// tick ahead: Node::drain), and a record from each of N nodes and to each (polls and their answers come and go
// together)
inline UdpBuffers udp_room(const device::NetworkSpec &net, const protocol::Settings &s, int N, const device::SocketLimits &max)
{
	auto of = [&](double mbit) { return (int64_t)(mbit * 1e3 / 8 * 2 * s.tick_ms / device::min_mtu) + 1 + N; };
	return udp_buffers(of(net.down_mbit), of(net.up_mbit), max);
}

// What a socket's buffer, `what`, asks of the device's limit on it: asked bytes (half what the kernel counts) against
// limit, its net.core.<name> (0: not said). "" if it fits, else why not.
std::string buf_over(const char *what, int64_t asked, int64_t limit, const char *name);
// Whether the buffers of a node's UDP sockets fit the device's limits (b.max, buf_over). "" if they fit (or the limits
// are not said), else which does not and the limit.
std::string bufs_over(const UdpBuffers &b);

// What the network takes at most on a node whose UDP sockets ask udp: the sockets' buffers as the kernel counts
// them (twice what is asked of it), the datagrams held until the core has sent them, and a shard's weights it pulls into
// its storage, as many ranges coming as its link down takes at once (Link::givers_at_once) and as many waiting to be
// written (Settings::range_kb). Each is the same at any scale
uint64_t network_bound(const UdpBuffers &udp, const protocol::Settings &set);

}	// namespace planning
