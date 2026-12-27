// What a node's UDP sockets ask: the room their buffers keep for what comes and goes at once, an item of a node's
// memory (planning/budget.h), against the device's limits. The runtime asks the kernel for them (runtime/net.h).
#pragma once
#include <cstdint>
#include <string>

#include "device/network.h"
#include "device/spec.h"
#include "protocol/base/layout.h"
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
// How many datagrams of talk (asks, answers and records: not the pieces of values, which the link's rate bounds) come to
// a node between two of its wakeups, two ticks apart at the most; as many leave it, for an ask heard is an answer said.
// Each term is a rule of the protocol's, and those that speak to a node in so short a time are few, whatever the nodes:
// - its counterparts: a value is asked of the node at the asker's place, so of a node the P - 1 other shards of its
//   stage ask and the P of the next, and it asks as many; the head's step, a node of each other stage. From each an ask
//   and the same ask again (asked every ask_again, longer than the two ticks), and to each;
// - the nodes that store its shard, each asked whether it is there as a range begins to be pulled: near_most of them,
//   and the ranges asked at once each begin at the next node on (two of each node that gives at once);
// - the other nodes of its shard, k - 1: asked at once for a value looked for, and whether they are there when the
//   node is to leave;
// - those that meet it: each node meets one node a meeting period, so one in five of these spans brings one, and more
//   than meetings_most next to never; a meeting is an ask, the column of how long ago each node was heard (a datagram
//   for each ago_most nodes), and the answer with its column;
// - the requesters, two datagrams each of those whose word it keeps.
// It grows with the nodes only by the nodes a shard and by the datagrams a column takes. No room is kept for every node
// of two stages asking one node at once, as when it alone holds a log: a buffer that is full loses a datagram, and what
// is lost is asked again.
constexpr int meetings_most = 8;
int64_t talk_at_once(const device::NetworkSpec &net, const protocol::Settings &s, const protocol::Layout &l);
// The room a node's socket keeps, in datagrams, for what comes and goes at once: what its link carries each way in two of
// the protocol's ticks, in datagrams of the least MTU (a node is ticked at least once a tick, and gives its link up a
// tick ahead: Node::drain), and the talk of that time (talk_at_once)
UdpBuffers udp_room(const device::NetworkSpec &net, const protocol::Settings &s, const protocol::Layout &l, const device::SocketLimits &max);

// What a socket's buffer, `what`, asks of the device's limit on it: asked bytes (half what the kernel counts) against
// limit, its net.core.<name> (0: not said). "" if it fits, else why not.
std::string buf_over(const char *what, int64_t asked, int64_t limit, const char *name);
// Whether the buffers of a node's UDP sockets fit the device's limits (b.max, buf_over). "" if they fit (or the limits
// are not said), else which does not and the limit.
std::string bufs_over(const UdpBuffers &b);

// What the network takes at most on a node whose UDP sockets ask udp: the sockets' buffers as the kernel counts
// them (twice what is asked of it) and the datagrams held until the core has sent them. The ranges a node pulls into its
// storage are not the network's: the node's residence says them (Residence::held_most)
uint64_t network_bound(const UdpBuffers &udp);

}	// namespace planning
