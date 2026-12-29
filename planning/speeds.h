// The speeds that a layout's times are reckoned from: the network's (link, delay, datagrams, core) and the bandwidth of
// the device's memory. Both come from the profiles given to the planning, never from the model's data.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "device/network.h"
#include "protocol/base/allreduce_load.h"
#include "protocol/base/settings.h"

namespace planning {

struct Speeds {
	device::NetworkSpec network;
	double memory_gbs = 0;  // the memory's bandwidth, GB/s (0: unknown, and reads are taken as free)
};

// How long the memory takes to read so many bytes, ms (0 if its bandwidth is unknown).
inline double read_ms(const Speeds &speeds, uint64_t bytes)
{
	return speeds.memory_gbs > 0 ? static_cast<double>(bytes) / (speeds.memory_gbs * 1e6) : 0;
}

struct AllreduceWay {
	bool is_handoff = false;    // the next stage adds it up (protocol::AllreduceLoad)
	bool may_be_sliced = true;  // it goes in slices where that is sooner (protocol::is_slicing_sooner). Else whole
};

// How long a step of token_count tokens waits at an all-reduce, ms, on the busiest node of a stage of P shards.
// per_token: the bytes of a node's partial sum. The link carries each way at its own rate, and the core takes each
// datagram in as it comes. So the longest of the three counts: the uplink, the downlink or the core. Each round adds
// one delay_ms, without the jitter.
inline double allreduce_ms(const device::NetworkSpec &network, int P, const protocol::AllreduceBytes &per_token,
	int token_count, const AllreduceWay &way = {})
{
	const size_t own_bytes = per_token.own * static_cast<size_t>(token_count);
	const size_t bytes = own_bytes + per_token.added * static_cast<size_t>(token_count);
	const protocol::SummedBy summed_by =
		way.is_handoff ? protocol::SummedBy::next_stage : protocol::SummedBy::own_stage;
	const bool in_slices = way.may_be_sliced &&
		protocol::is_slicing_sooner(
			network.up_mbit, network.one_way_delay_ms(), P, bytes, own_bytes, summed_by);
	const protocol::AllreduceLoad load = protocol::allreduce_load(
		P, bytes, in_slices ? protocol::Exchange::in_slices : protocol::Exchange::whole, own_bytes, summed_by);
	const double link_ms =
		std::max(load.uplink_bytes / network.up_mbit, load.downlink_bytes / network.down_mbit) * 8 / 1e3;
	const double core_ms = (load.received_datagrams * static_cast<double>(network.core.message_in_ns()) +
				       load.sent_datagrams * static_cast<double>(network.core.datagram_out_ns)) /
		1e6;
	return std::max(link_ms, core_ms) + load.rounds * network.delay_ms;
}

}  // namespace planning
