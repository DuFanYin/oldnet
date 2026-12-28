// The devices a node can stand for: each device's facts, and what they charge a node
// for its CPU, its memory, its storage and its core's network work. A run's plan says its nodes' device
// (runtime/run_plan.h writes a device's lines and reads them); the simulation's is the compute node's (duo256m()).
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "device/core.h"

namespace device {

// A read or a write of the device's storage waits its latency, then its bytes at the storage's rate. Its size bounds
// what a node's storage holds by the layout, which a plan's budget checks before anything starts (planning/budget.h)
struct StorageSpec {
	double mbs = 0;  // MB/s; 0: no limit
	double ms = 0;   // latency of one read or write
	double gb = 0;   // its size, GB (10^9 bytes, as a card's is said); 0: not said
	bool on() const { return mbs > 0 || ms > 0; }
	uint64_t bytes() const { return (uint64_t)(gb * 1e9); }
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
	double memory_gbs = 0;  // its memory's bandwidth, GB/s (bytes per ns)
	size_t cache = 0;       // a core's cache, bytes (runtime/emulated/device_cache.h)
	uint64_t memory = 0;    // bytes; 0: not said
	StorageSpec storage;
	// its one core's high work, wall time: the kernel's network work and the protocol's (device/core.h, CoreCosts;
	// all 0: not charged)
	CoreCosts core;
	SocketLimits sock;  // its sockets' buffers: the budget's must fit them, or the plan is refused
	bool padded() const { return ops > 0 || sw > 0; }
};

// What a device's core costs are reckoned from, measured on the host: the kernel's work on a datagram taken in and on
// one sent (us of a host thread, on plain veth) at the host's clock then (host_ghz: its highest, which an unlocked
// run's cores run at); the host's cycles an instruction of the protocol's code takes. Not the instructions a message
// stands for: those are the protocol's on a layout, not the device's (a layout's profile has them as simulate
// --protocol-cost counted them)
struct CoreMeasured {
	double host_ghz, kernel_in_us, kernel_out_us, protocol_cpi;
};
inline constexpr CoreMeasured core_measured{ 5.4876, 1.09, 0.48, 0.8 };

// A device as its facts give it
struct DeviceFacts {
	std::string_view name;
	double ops_ghz = 0, sw_ghz = 0;  // its core as a host core's clock, GHz: graph ops, the rest; 0: not emulated
	double memory_gbs = 0;           // its memory's bandwidth, GB/s
	size_t cache_kib = 0;            // a core's cache
	double memory_mib = 0;           // what a node may use of its memory
	double graph_cap_mib = -1;  // what a node keeps of its steps' graphs (model/run/graph_cache.h); below 0: no cap
	StorageSpec storage;
	SocketLimits sock;  // its OS image's; not said: the machine's own
	bool emulated() const { return ops_ghz > 0 && sw_ghz > 0; }
};

// duo256m: the compute node the system is sized for (one Cortex-A53 at 1 GHz with 256 MB in the package, a Milk-V Duo
// 256M's class), in absolute numbers: a host core at 0.25 GHz, 0.5 GB/s, a microSD card of 32 GB (such a board's usual
// card) at 20 MB/s and 0.5 ms an access, an OS image's socket limits of 4 MiB (what a node's sockets ask is two of the
// protocol's ticks of its link each way, and the messages of that time: planning/sockets.h, udp_room). host:
// the host's own CPU, not emulated (a run of the network alone).
inline constexpr DeviceFacts devices[] = {
	{ .name = "duo256m",
		.ops_ghz = 0.25,
		.sw_ghz = 0.25,
		.memory_gbs = 0.5,
		.cache_kib = 2048,
		.memory_mib = 200,
		.graph_cap_mib = 16,
		.storage = { 20, 0.5, 32 },
		.sock = { 4194304, 4194304 } },
	{ .name = "host", .memory_gbs = 10, .memory_mib = 4096, .storage = {}, .sock = {} },
};
inline constexpr const DeviceFacts &compute_node = devices[0];

// the device of that name, or null
inline const DeviceFacts *device_named(std::string_view name)
{
	for (const DeviceFacts &d : devices)
		if (d.name == name)
			return &d;
	return nullptr;
}

// What a device's core is charged, wall ns at no dilation (device/core.h): the kernel's work, as measured, at the
// device's clock for the rest (single-threaded work); an instruction of the protocol's, its cycles at that clock; all 0
// if its CPU is not emulated. A message's instructions are left 0: the layout's to say (CoreCosts)
inline CoreCosts core_costs(const DeviceFacts &d)
{
	if (!d.emulated())
		return {};
	const CoreMeasured &m = core_measured;
	const double f = m.host_ghz / d.sw_ghz * 1e3;
	return { (uint64_t)std::llround(m.kernel_in_us * f), (uint64_t)std::llround(m.kernel_out_us * f),
		(uint64_t)std::llround(m.protocol_cpi / d.sw_ghz * 1e3), 0 };
}

// The compute node as the simulation and the tests take it. Its memory and its sockets are left unsaid (a node's budget
// and limits are a run's plan's), and so is its CPU's speed against the host's (ops, sw), which is the host's to
// measure.
inline DeviceSpec duo256m()
{
	const DeviceFacts &d = compute_node;
	return { .memory_gbs = d.memory_gbs,
		.cache = d.cache_kib * 1024,
		.storage = d.storage,
		.core = core_costs(d),
		.sock = {} };
}

}  // namespace device
