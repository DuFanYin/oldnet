// The device a node stands for (docs/compute.md, Nodes as devices): what its CPU, its memory, its storage and its
// core's network work cost, and how much memory and socket buffer it has. The numbers come from the run's plan (runtime/run_plan.h), which takes them from
// emulator/devices.py; duo256m() below is the one fixed here.
#pragma once
#include <cstddef>
#include <cstdint>

#include "device/core.h"

namespace device {

// A read or a write of the device's storage waits its latency, then its bytes at the storage's rate.
struct StorageSpec {
	double mbs = 0;		// MB/s; 0: no limit
	double ms = 0;		// latency of one read or write
	bool on() const { return mbs > 0 || ms > 0; }
	// ns that ops reads or writes of bytes in all take
	uint64_t ns(uint64_t ops, uint64_t bytes) const
	{
		return (uint64_t)(ops * ms * 1e6 + (mbs > 0 ? bytes / (mbs * 1e6) * 1e9 : 0));
	}
};

// The most one socket may ask for its buffers, receiving and sending: the device's OS image's net.core.rmem_max and
// wmem_max. 0: not said.
struct SocketLimits {
	int64_t rmem = 0, wmem = 0;
	bool said() const { return rmem > 0 || wmem > 0; }
};

struct DeviceSpec {
	// the CPU: wall ns a node adds per ns of its host thread's CPU, for graph ops (ops) and for the rest of
	// its work (sw); both 0: not emulated
	double ops = 0, sw = 0;
	double gbs = 0;			// its memory's bandwidth, GB/s (bytes per ns)
	size_t cache = 0;		// a core's cache, bytes (model/run/pad.h, DeviceCache)
	uint64_t memory = 0;		// bytes; 0: not said
	StorageSpec storage;
	// its one core's high work, wall time: the kernel's network work and the protocol's (device/core.h, CoreCosts; all
	// 0: not charged)
	CoreCosts core;
	SocketLimits sock;		// its sockets' buffers: the budget's must fit them, or the plan is refused
	bool padded() const { return ops > 0 || sw > 0; }
};

// The compute node the system is sized for, a Milk-V Duo 256M, as emulator/devices.py has it: the simulation's device
// and the tests' (tests/experiments/test_padding.py checks the two agree); a run takes its device from its plan. Its
// memory is left 0 (not watched: a node's budget is the plan's), and so is its CPU's speed against the host's (ops,
// sw), which is the host's to measure.
inline DeviceSpec duo256m()
{
	return { .gbs = 0.5, .cache = 2048 * 1024, .storage = { 20, 0.5 }, .core = { 23926, 10536, 3200, 10100 }, .sock = {} };
}

}	// namespace device
