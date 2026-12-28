// The speeds that a layout's times are reckoned from: the network's (link, delay, datagrams, core) and the bandwidth of
// the device's memory. Both come from the profiles given to the planning, never from the model's data.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "device/network.h"
#include "protocol/base/allreduce_load.h"

namespace planning {

// memory_gbs: the bandwidth of the device's memory, GB/s (0: unknown, reads are taken as free).
struct Speeds {
	device::NetworkSpec net;
	double memory_gbs = 0;
};

// Milliseconds the memory takes to read `bytes` bytes (0 if its bandwidth is unknown).
inline double read_ms(const Speeds &speeds, uint64_t bytes)
{
	return speeds.memory_gbs > 0 ? (double)bytes / (speeds.memory_gbs * 1e6) : 0;
}

// Milliseconds that an all-reduce takes the busiest node (protocol::AllreduceLoad). The link carries each way at its
// own rate, and the core takes each datagram in as it comes. So the longest of the three counts: the link up, the link
// down or the core. Each round adds one delay.
inline double allreduce_ms(
	const device::NetworkSpec &net, int P, size_t bytes, bool slices, size_t own = 0, bool handoff = false)
{
	const protocol::AllreduceLoad load = protocol::allreduce_load(P, bytes, slices, own, handoff);
	const double link_ms = std::max(load.up / net.up_mbit, load.down / net.down_mbit) * 8 / 1e3;
	const double core_ms = (load.in * (double)net.core.message_in() + load.out * (double)net.core.out) / 1e6;
	return std::max(link_ms, core_ms) + load.rounds * net.delay_ms;
}

// Milliseconds that a step of token_count tokens waits at one all-reduce, on the busiest node of a stage of P nodes a
// layer. own, added: the bytes a token of a node's partial sum. It is exchanged whole or in slices, as the protocol
// would send it. handoff: the next stage adds it up.
inline double allreduce_ms(
	const Speeds &speeds, int P, uint64_t own, uint64_t added, int token_count, bool handoff = false)
{
	const device::NetworkSpec &net = speeds.net;
	const size_t bytes = (size_t)(own + added) * (size_t)token_count, own_bytes = (size_t)own * (size_t)token_count;
	const bool in_slices =
		protocol::is_slicing_sooner(net.up_mbit, net.one_way_delay_ms(), P, bytes, own_bytes, handoff);
	return allreduce_ms(net, P, bytes, in_slices, own_bytes, handoff);
}

}  // namespace planning
