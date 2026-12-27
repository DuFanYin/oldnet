// What an all-reduce puts on a node: the datagrams that its values go in, the bytes on the node's link each way, and
// whether the all-reduce goes in slices. The protocol sends by these rules. The planning and the simulator reckon by
// them.
#pragma once
#include <cstddef>
#include <cstdint>

#include "device/network.h"

namespace protocol {

// ---- how a value travels

// The bytes of a value in one piece. A datagram carries one piece. The smallest MTU has room for a piece, the IP and
// UDP headers and what the protocol says beside it (transport/datagram.h). The value's last piece may have fewer bytes.
constexpr uint32_t piece_bytes = 896;

// How many pieces a value has. An empty value has one, which is empty.
constexpr uint32_t count_pieces(size_t bytes)
{
	return bytes == 0 ? 1 : (uint32_t)((bytes + piece_bytes - 1) / piece_bytes);
}

// The most bytes that a value puts on a link: its own, and with each piece all that a datagram of the smallest MTU has
// beside a piece.
inline double wire_bytes(size_t bytes)
{
	return (double)bytes + (double)count_pieces(bytes) * (double)(device::min_mtu - piece_bytes);
}

// ---- how an all-reduce travels

// The largest of P slices of `bytes` added bytes. Slices are cut between words of 4 bytes (slice_range in reduce.h).
inline size_t largest_slice(size_t bytes, int P)
{
	const size_t words = bytes / 4;
	return 4 * ((words + (size_t)P - 1) / (size_t)P);
}

// What an all-reduce among P shards puts on a node, from the first partial sum sent until the node has the sum.
//
// A partial sum has `bytes` bytes. The first `own` of them are the node's own and are taken as they are. The rest are
// added.
// - Whole: a node sends its partial sum to a node of each other shard and takes in theirs. This is one round.
// - In slices: a node first sends each of the others one slice of its added bytes. It adds up the slice that is its own
//   and sends that slice of the sum, with its own bytes before it, to each of the others. These are two rounds.
//
// In a handoff the P nodes of the next stage add up the partial sums. So each partial sum, or each of its slices, goes
// to P nodes instead of P - 1. In slices, the two rounds are on the links of two nodes, and they are counted as if they
// were on one.
struct AllreduceLoad {
	double up = 0, down = 0;  // bytes
	double in = 0, out = 0;   // datagrams
	int rounds = 1;
};

inline AllreduceLoad allreduce_load(int P, size_t bytes, bool slices, size_t own = 0, bool handoff = false)
{
	AllreduceLoad load;
	// How many nodes a partial sum (or its slices) goes to, and comes from.
	const int node_count = handoff ? P : P - 1;
	if (!slices) {
		load.up = load.down = node_count * wire_bytes(bytes);
		load.out = load.in = node_count * (double)count_pieces(bytes);
		return load;
	}
	const size_t slice_bytes = largest_slice(bytes - own, P);
	load.rounds = 2;
	load.up = load.down = node_count * wire_bytes(slice_bytes) + (P - 1) * wire_bytes(own + slice_bytes);
	load.out = load.in =
		node_count * (double)count_pieces(slice_bytes) + (P - 1) * (double)count_pieces(own + slice_bytes);
	return load;
}

// Whether an all-reduce goes in slices. It does if the bytes that slices save the uplink, at up_mbit, take longer than
// one_way_delay_ms: the slices' second round adds one delay, and one_way_delay_ms is the delay at its longest. Only
// added bytes are sliced, and a slice has at least one word. With P < 2 nothing is sliced.
//
// The protocol reckons with the rate and the delay of its settings, the planning with the network's. They are the same
// if the settings are the network's (set_from_network).
inline bool is_slicing_sooner(
	double up_mbit, double one_way_delay_ms, int P, size_t bytes, size_t own = 0, bool handoff = false)
{
	if (P < 2 || own > bytes || (bytes - own) % 4 || (bytes - own) / 4 < (size_t)P)
		return false;
	const double saved =
		allreduce_load(P, bytes, false, own, handoff).up - allreduce_load(P, bytes, true, own, handoff).up;
	return saved * 8 / (up_mbit * 1e3) > one_way_delay_ms;
}

}  // namespace protocol
