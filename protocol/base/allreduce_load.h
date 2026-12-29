// What the pieces of a value and an all-reduce put on a node's link, and whether an all-reduce is exchanged in slices.
// The protocol decides by these functions; the planning and the simulator reckon with them.
#pragma once
#include <cstddef>
#include <cstdint>

#include "common/numbers.h"
#include "device/network.h"

namespace protocol {

// ---- how a value travels

// The bytes of a value in one piece; the value's last piece may have fewer. A piece and everything a datagram carries
// beside it fit the smallest MTU (checked in protocol/transport/datagram.h).
constexpr uint32_t piece_bytes = 896;

// An empty value has one piece, which has no bytes.
constexpr uint32_t count_pieces(size_t bytes)
{
	return bytes == 0 ? 1 : common::narrow<uint32_t>((bytes + piece_bytes - 1) / piece_bytes);
}

// The most bytes that a value puts on a link: its own, and with each piece all that the smallest MTU leaves beside a
// piece.
inline double wire_bytes(size_t bytes)
{
	return static_cast<double>(bytes) +
		static_cast<double>(count_pieces(bytes)) * static_cast<double>(device::min_mtu - piece_bytes);
}

// ---- how an all-reduce travels

// The largest of the P slices that `bytes` added bytes are cut into (slice_range in protocol/base/reduce.h).
inline size_t largest_slice(size_t bytes, int P)
{
	const size_t words = bytes / 4;
	return 4 * ((words + static_cast<size_t>(P) - 1) / static_cast<size_t>(P));
}

// What an all-reduce among P shards puts on a node's link, from the first partial sum sent until the node has the sum.
// A partial sum has `bytes` bytes; the first `own` of them are not summed.
// - Whole: one round. The node sends its partial sum to a node of each other shard, and takes in theirs.
// - In slices: two rounds. The node sends each other shard a slice of its added bytes, then sends each of them its own
//   slice of the sum with its own bytes.
//
// A handoff's partial sums are summed by the P shards of the next stage, so each goes to P nodes. In slices the second
// round is on the links of that stage; it is counted here as if it were on the same link as the first.
struct AllreduceLoad {
	double uplink_bytes = 0, downlink_bytes = 0;        // bytes
	double received_datagrams = 0, sent_datagrams = 0;  // datagrams
	int rounds = 1;
};

enum class Exchange : uint8_t { whole, in_slices };
enum class SummedBy : uint8_t { own_stage, next_stage };  // next_stage: a handoff

inline AllreduceLoad allreduce_load(int P, size_t bytes, Exchange exchange, size_t own, SummedBy summed_by)
{
	AllreduceLoad load;
	// How many nodes a partial sum, or its slices, goes to and comes from.
	const int node_count = summed_by == SummedBy::next_stage ? P : P - 1;
	if (exchange == Exchange::whole) {
		load.uplink_bytes = load.downlink_bytes = node_count * wire_bytes(bytes);
		load.sent_datagrams = load.received_datagrams = node_count * static_cast<double>(count_pieces(bytes));
		return load;
	}
	const size_t slice_bytes = largest_slice(bytes - own, P);
	load.rounds = 2;
	load.uplink_bytes = load.downlink_bytes =
		node_count * wire_bytes(slice_bytes) + (P - 1) * wire_bytes(own + slice_bytes);
	load.sent_datagrams = load.received_datagrams = node_count * static_cast<double>(count_pieces(slice_bytes)) +
		(P - 1) * static_cast<double>(count_pieces(own + slice_bytes));
	return load;
}

// Whether an all-reduce is exchanged in slices: the bytes that slices save on the uplink take longer to send than the
// one more delay of their second round. one_way_delay_ms: the longest a datagram takes. False where the added bytes are
// not whole words, or fewer words than shards.
inline bool is_slicing_sooner(
	double up_mbit, double one_way_delay_ms, int P, size_t bytes, size_t own, SummedBy summed_by)
{
	const bool has_word_per_slice =
		own <= bytes && (bytes - own) % 4 == 0 && (bytes - own) / 4 >= static_cast<size_t>(P);
	if (P < 2 || !has_word_per_slice)
		return false;
	const double saved = allreduce_load(P, bytes, Exchange::whole, own, summed_by).uplink_bytes -
		allreduce_load(P, bytes, Exchange::in_slices, own, summed_by).uplink_bytes;
	return saved * 8 / (up_mbit * 1e3) > one_way_delay_ms;
}

}  // namespace protocol
