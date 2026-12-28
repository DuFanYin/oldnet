// The devices that a node can stand for: each device's facts, and what they charge a node for its CPU, its memory, its
// storage and its core's network work. A run's plan says its nodes' device (runtime/run_plan.h writes a device's lines
// and reads them). The simulation's is the compute node (duo256m).
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "device/core.h"

namespace device {

// A read or a write of the device's storage takes the latency, then its bytes at the storage's rate. The storage's size
// bounds what a node stores by the layout, which a plan's budget checks before anything starts (planning/budget.h).
struct StorageSpec {
	double rate_mbs = 0;    // MB/s (0: no limit)
	double latency_ms = 0;  // of one read or write
	double size_gb = 0;     // 10^9 bytes, as a card's size is said (0: not said)
	bool has_duration() const { return rate_mbs > 0 || latency_ms > 0; }
	uint64_t size_bytes() const { return (uint64_t)(size_gb * 1e9); }
	// How long so many reads or writes take, of so many bytes in all.
	uint64_t duration_ns(uint64_t accesses, uint64_t bytes) const
	{
		return (uint64_t)(accesses * latency_ms * 1e6 + (rate_mbs > 0 ? bytes / (rate_mbs * 1e6) * 1e9 : 0));
	}
};

// The most that one socket may ask for each of its buffers: net.core.rmem_max and wmem_max of the device's OS image. 0:
// not said.
struct SocketLimits {
	int64_t max_receive_bytes = 0, max_send_bytes = 0;
	bool is_given() const { return max_receive_bytes > 0 || max_send_bytes > 0; }
};

struct DeviceSpec {
	// The CPU: how many ns a node adds to each ns of its host thread's CPU, for the ops of its graphs and for the
	// rest of its work. Both 0: the CPU is not emulated.
	double extra_ns_per_op_ns = 0, extra_ns_per_other_ns = 0;
	double memory_gbs = 0;      // the memory's bandwidth, GB/s, which is bytes a ns
	size_t cache_bytes = 0;     // a core's cache (runtime/emulated/device_cache.h)
	uint64_t memory_bytes = 0;  // 0: not said
	StorageSpec storage;
	CoreCosts core;              // the high work of the one core: the kernel's network work and the protocol's
	SocketLimits socket_limits;  // a plan whose budget needs larger buffers is refused
	bool is_cpu_emulated() const { return extra_ns_per_op_ns > 0 || extra_ns_per_other_ns > 0; }
};

// What a device's core costs are reckoned from, measured on the host.
// - The kernel's work on a datagram taken in, and on one sent: us of a host thread, on plain veth, at host_ghz. That is
//   the host's highest frequency, which the cores of a run without a locked frequency run at.
// - protocol_cpi: how many of the host's cycles an instruction of the protocol's code takes.
// The instructions that a message stands for are not here. They are the protocol's on a layout, not the device's, and a
// layout's profile has them as simulate --protocol-cost counted them.
struct MeasuredCore {
	double host_ghz, kernel_in_us, kernel_out_us, protocol_cpi;
};
inline constexpr MeasuredCore measured_core{ 5.4876, 1.09, 0.48, 0.8 };

// A device as its facts give it.
struct DeviceFacts {
	std::string_view name;
	// The frequency at which a host core would do as much as the device's: the ops of graphs, and the rest of a
	// node's work. 0: the CPU is not emulated.
	double ops_ghz = 0, other_ghz = 0;
	double memory_gbs = 0;  // the memory's bandwidth
	size_t cache_kib = 0;   // a core's cache
	double memory_mib = 0;  // how much of its memory a node may use
	double graph_cap_mib =
		-1;  // how much a node keeps of its steps' graphs (model/run/graph_cache.h; below 0: no cap)
	StorageSpec storage;
	SocketLimits socket_limits;  // the OS image's (not said: the limits are those of the machine that it runs on)
	bool is_cpu_emulated() const { return ops_ghz > 0 && other_ghz > 0; }
};

// duo256m: the compute node the system is sized for (one Cortex-A53 at 1 GHz with 256 MB in the package, a Milk-V Duo
// 256M's class), in absolute numbers: a host core at 0.25 GHz, 0.5 GB/s, a microSD card of 32 GB (such a board's usual
// card) at 20 MB/s and 0.5 ms an access, an OS image's socket limits of 4 MiB (what a node's sockets ask is two of the
// protocol's ticks of its link each way, and the messages of that time: planning/sockets.h, udp_room). host:
// the host's own CPU, not emulated (a run of the network alone).
inline constexpr DeviceFacts devices[] = {
	{ .name = "duo256m",
		.ops_ghz = 0.25,
		.other_ghz = 0.25,
		.memory_gbs = 0.5,
		.cache_kib = 2048,
		.memory_mib = 200,
		.graph_cap_mib = 16,
		.storage = { 20, 0.5, 32 },
		.socket_limits = { 4194304, 4194304 } },
	{ .name = "host", .memory_gbs = 10, .memory_mib = 4096, .storage = {}, .socket_limits = {} },
};
inline constexpr const DeviceFacts &compute_node = devices[0];

// The device of that name (null: there is none).
inline const DeviceFacts *find_device(std::string_view name)
{
	for (const DeviceFacts &facts : devices)
		if (facts.name == name)
			return &facts;
	return nullptr;
}

// What a device's core is charged (device/core.h), ns of the device's clock. The kernel's work and an instruction of
// the protocol's take the cycles that they were measured to take, at the clock that the device has for work outside a
// graph's ops. All 0 if its CPU is not emulated. A message's instructions are left 0, for a layout says them
// (CoreCosts).
inline CoreCosts make_core_costs(const DeviceFacts &facts)
{
	if (!facts.is_cpu_emulated())
		return {};
	const double device_ns_per_host_us = measured_core.host_ghz / facts.other_ghz * 1e3;
	return { (uint64_t)std::llround(measured_core.kernel_in_us * device_ns_per_host_us),
		(uint64_t)std::llround(measured_core.kernel_out_us * device_ns_per_host_us),
		(uint64_t)std::llround(measured_core.protocol_cpi / facts.other_ghz * 1e3), 0 };
}

// The compute node as the simulation and the tests take it. Its memory and its sockets are left unsaid (a node's budget
// and limits are a run's plan's), and so is its CPU's speed against the host's (extra_ns_per_op_ns), which is the
// host's to measure.
inline DeviceSpec make_duo256m()
{
	return { .memory_gbs = compute_node.memory_gbs,
		.cache_bytes = compute_node.cache_kib * 1024,
		.storage = compute_node.storage,
		.core = make_core_costs(compute_node),
		.socket_limits = {} };
}

}  // namespace device
