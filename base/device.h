// The device a node stands for, as its time is charged (docs/compute.md, Nodes as devices): what its CPU, its
// memory and its storage cost. The numbers come from the run's plan (runtime/run_plan.h), which takes them from
// src/emulator/devices.py; none is fixed here.
#pragma once
#include <cstddef>
#include <cstdint>

#include "base/core.h"

namespace base {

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

struct Device {
	// the CPU: wall ns a node adds per ns of its host thread's CPU, for graph ops (ops) and for the rest of
	// its work (sw); both 0: not emulated
	double ops = 0, sw = 0;
	double gbs = 0;			// its memory's bandwidth, GB/s (bytes per ns)
	size_t cache = 0;		// a core's cache, bytes (model/run/pad.h, DeviceCache)
	StorageSpec storage;
	// its one core's high work, wall ns: the protocol's and the kernel's network work (base/core.h; all 0: not charged)
	CoreCosts core;
	bool padded() const { return ops > 0 || sw > 0; }
};

}	// namespace base
