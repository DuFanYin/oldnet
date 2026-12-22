// What a layout's times are reckoned from: the network (its link, delay, datagrams and core) and the device's memory's
// bandwidth. The planning takes both of the profiles it is given, never of the model's data.
#pragma once
#include <cstddef>
#include <cstdint>

#include "device/network.h"

namespace planning {

// the network, and the device's memory's bandwidth (GB/s: bytes per ns; 0: not said, reads taken as free)
struct Speeds {
	device::NetworkSpec net;
	double gbs = 0;
};

// The time the device's memory takes to read `bytes` bytes (0 with its bandwidth not said)
inline double read_ms(const Speeds &v, uint64_t bytes)
{
	return v.gbs > 0 ? (double)bytes / (v.gbs * 1e6) : 0;
}

// The time a step of T tokens of a stage of P nodes a layer waits at an all-reduce on its busiest node, a node's partial
// sum of it `own` and `added` bytes a token, whole or in slices as the protocol sends it (device/network.h,
// allreduce_ms_as_sent; handoff: the next stage adds it)
inline double allreduce_ms(const Speeds &v, int P, uint64_t own, uint64_t added, int T, bool handoff = false)
{
	return device::allreduce_ms_as_sent(v.net, P, (size_t)(own + added) * (size_t)T, (size_t)own * (size_t)T, handoff);
}

}	// namespace planning
