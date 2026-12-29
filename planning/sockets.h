// How much room the buffers of a node's UDP socket need for the datagrams that come and go at once, and whether the
// device's limits allow it. It is an item of a node's memory (planning/budget.h). The runtime requests the buffers from
// the kernel (runtime/udp_socket.h).
#pragma once
#include <cstdint>
#include <string>

#include "device/network.h"
#include "device/spec.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"

namespace planning {

// What the kernel charges a socket for one datagram of up to about 1.7 KB (a piece of a value is one): the 2 KB that it
// keeps its bytes in, and 256 bytes for its record of it. The kernel doubles the size it is asked for. A datagram that
// does not fit is lost.
constexpr int64_t datagram_charge = 2304;
struct UdpBuffers {
	int64_t receive_bytes = 0, send_bytes = 0;  // as the kernel counts them: twice the size requested
	// The device's: no buffer is requested, or forced, beyond them.
	device::SocketLimits limits;
};
// The buffers that hold so many datagrams at once each way.
inline UdpBuffers udp_buffers(int64_t received_datagrams, int64_t sent_datagrams, const device::SocketLimits &limits)
{
	return UdpBuffers{ received_datagrams * datagram_charge, sent_datagrams * datagram_charge, limits };
}
// How many datagrams that carry no piece reach a node between two of its wakeups, at most two ticks apart. As many
// leave it, since an ask is answered. (Pieces are bounded by the link's rate.) Each term follows from a rule of the
// protocol:
// - its counterparts: the P - 1 other shards of its stage and the P of the next ask it for values, and it asks as many;
//   for the head's step, one node of each other stage. Each sends an ask and at most one repeat of it, as
//   retry_interval is longer than two ticks;
// - the nodes that store its shard: max_candidates_looked_at of them are asked whether they are there when a pull
//   begins, and the ranges asked for at once each begin at the next node on (two for each provider);
// - the other nodes of its shard: they are asked at once for a value that is searched for, and whether they are
//   there before the node leaves;
// - gossip: each node starts one gossip a gossip interval, with the next node in turn. Even if two ticks lasted a whole
//   interval and the nodes' turns had nothing to do with each other, one would ask this node on average, and more than
//   max_gossip_partners once in a million times. A gossip is an ask, the liveness ages (a datagram for each
//   max_age_nodes nodes), and an answer with its column;
// - the requesters: two datagrams from each one whose word it keeps.
//
// No room is kept for a rare burst, such as every node of two stages asking the only holder of a log at once. A full
// buffer loses a datagram, and what is lost is asked for again.
constexpr int max_gossip_partners = 8;
int64_t max_messages_at_once(const protocol::Settings &settings, const protocol::Layout &layout);
// The buffers of a node's socket: what its link carries each way in two ticks, in datagrams of the smallest MTU, and
// max_messages_at_once. Two ticks, because a node is called at least once a tick and gives its uplink work for one tick
// ahead (Node::use_free_uplink).
UdpBuffers udp_room(const device::NetworkSpec &network, const protocol::Settings &settings,
	const protocol::Layout &layout, const device::SocketLimits &limits);

// "" if a buffer fits the device's limit, else why not. what: the buffer, for the message. asked: the bytes requested,
// half of what the kernel counts. limit: the device's net.core.<name> (0: unknown, everything fits).
std::string buffer_refusal(const char *what, int64_t asked, int64_t limit, const char *name);
// The same for both buffers of a node's socket, against buffers.limits.
std::string buffers_refusal(const UdpBuffers &buffers);

// The most memory the network takes on a node: the socket's buffers as the kernel counts them, and the datagrams held
// until the core has sent them. The ranges a node pulls into its storage are counted by HostedShard::max_memory_bytes.
uint64_t network_bound(const UdpBuffers &udp);

}  // namespace planning
