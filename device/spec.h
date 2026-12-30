// The devices that a node can stand for, and what they charge a node for its CPU, its memory, its storage and its
// core's network work.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

#include "common/numbers.h"
#include "device/core.h"

namespace device {

// The device's storage: a read or a write takes the latency, then its bytes at the rate. Neither is below 0: whoever
// reads a spec refuses one that is.
struct StorageSpec {
	double rate_mbs = 0;    // MB/s (0: no limit)
	double latency_ms = 0;  // of one read or write
	double size_gb = 0;     // 10^9 bytes (0: not said)
	bool has_duration() const { return rate_mbs > 0 || latency_ms > 0; }
	uint64_t size_bytes() const { return static_cast<uint64_t>(size_gb * 1e9); }
	// Of so many reads or writes, of so many bytes in all. std::fma rounds the last product and the sum once,
	// whatever the compiler would do with them: left to it, a duration differs by a nanosecond from one build to
	// another.
	uint64_t duration_ns(uint64_t accesses, uint64_t bytes) const
	{
		const double transfer_ns = rate_mbs > 0 ? static_cast<double>(bytes) / (rate_mbs * 1e6) * 1e9 : 0;
		return static_cast<uint64_t>(std::fma(static_cast<double>(accesses) * latency_ms, 1e6, transfer_ns));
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
	size_t cache_bytes = 0;     // a core's cache
	uint64_t memory_bytes = 0;  // 0: not said
	StorageSpec storage;
	CoreCosts core;
	SocketLimits socket_limits;
	bool is_cpu_emulated() const { return extra_ns_per_op_ns > 0 || extra_ns_per_other_ns > 0; }
};

// What a device's core costs are reckoned from, measured on the host: the kernel's work on a datagram taken in and on
// one sent, us of a host thread at host_ghz, and how many cycles an instruction of the protocol's code takes.
struct MeasuredCore {
	double host_ghz, kernel_in_us, kernel_out_us, protocol_cpi;
};
inline constexpr MeasuredCore measured_core{ 5.4876, 1.09, 0.48, 0.8 };

struct DeviceFacts {
	std::string_view name;
	// The frequency at which a host core would do as much as the device's, for the ops of graphs and for the rest
	// of a node's work. 0: the CPU is not emulated.
	double ops_ghz = 0, other_ghz = 0;
	double memory_gbs = 0;                     // the memory's bandwidth
	size_t cache_kib = 0;                      // a core's cache
	double memory_mib = 0;                     // how much of its memory a node may use
	std::optional<double> graph_cap_mib = {};  // how much a node keeps of its steps' graphs (none: no cap)
	StorageSpec storage;
	SocketLimits socket_limits;  // of the OS image (0: those of the machine that it runs on)
	bool is_cpu_emulated() const { return ops_ghz > 0 && other_ghz > 0; }
	constexpr std::optional<uint64_t> graph_cap_bytes() const
	{
		return graph_cap_mib ? std::optional(common::mib_to_bytes(*graph_cap_mib)) : std::nullopt;
	}
};

// duo256m is the compute node that the system is sized for: one Cortex-A53 at 1 GHz with 256 MB of memory, as a Milk-V
// Duo 256M has, and a microSD card. host is the host's own CPU, not emulated.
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

// Null: there is none.
inline const DeviceFacts *find_device(std::string_view name)
{
	for (const DeviceFacts &facts : devices)
		if (facts.name == name)
			return &facts;
	return nullptr;
}

// What a device's core is charged, ns of the device's clock: the cycles measured on the host, at the frequency that the
// device has for work outside a graph's ops. All 0 if its CPU is not emulated. A message's instructions are left 0: a
// layout says them.
inline CoreCosts make_core_costs(const DeviceFacts &facts)
{
	if (!facts.is_cpu_emulated())
		return {};
	const double device_ns_per_host_us = measured_core.host_ghz / facts.other_ghz * 1e3;
	return { static_cast<uint64_t>(std::llround(measured_core.kernel_in_us * device_ns_per_host_us)),
		static_cast<uint64_t>(std::llround(measured_core.kernel_out_us * device_ns_per_host_us)),
		static_cast<uint64_t>(std::llround(measured_core.protocol_cpi / facts.other_ghz * 1e3)), 0 };
}

// The compute node as the simulation and the tests take it. Its memory, its sockets' limits and its CPU's speed against
// the host's are left unsaid.
inline DeviceSpec make_duo256m()
{
	return { .memory_gbs = compute_node.memory_gbs,
		.cache_bytes = compute_node.cache_kib * 1024,
		.storage = compute_node.storage,
		.core = make_core_costs(compute_node),
		.socket_limits = {} };
}

}  // namespace device
