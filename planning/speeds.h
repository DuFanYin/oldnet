// The speeds that a layout's times are reckoned from: the network's (link, delay, datagrams, core) and the bandwidth of
// the device's memory. Both come from the profiles given to the planning, never from the model's data.
#pragma once
#include <cstddef>
#include <cstdint>

#include "device/network.h"

namespace planning {

// gbs: the bandwidth of the device's memory, GB/s (0: unknown, reads are taken as free).
struct Speeds {
	device::NetworkSpec net;
	double gbs = 0;
};

// Milliseconds the memory takes to read `bytes` bytes (0 if its bandwidth is unknown).
inline double read_ms(const Speeds &speeds, uint64_t bytes)
{
	return speeds.gbs > 0 ? (double)bytes / (speeds.gbs * 1e6) : 0;
}

// Milliseconds that a step of token_count tokens waits at one all-reduce, on the busiest node of a stage of P nodes a
// layer. own, added: the bytes a token of a node's partial sum. It is exchanged whole or in slices, as the protocol
// would send it (device::allreduce_ms_as_sent). handoff: the next stage adds it up.
inline double allreduce_ms(
	const Speeds &speeds, int P, uint64_t own, uint64_t added, int token_count, bool handoff = false)
{
	return device::allreduce_ms_as_sent(
		speeds.net, P, (size_t)(own + added) * (size_t)token_count, (size_t)own * (size_t)token_count, handoff);
}

}  // namespace planning
