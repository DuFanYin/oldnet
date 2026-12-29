// The lines of a run's plan that say a device and the default network (runtime/run_plan.h has what each line means).
// experiments/run copies them into the plan it writes, and formulas/ takes the device's numbers of them (device-info
// --device).
#pragma once
#include <algorithm>
#include <cstdint>
#include <format>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "device/network.h"
#include "device/spec.h"

namespace device {

// The host's net.core.<name>. Throws if it cannot be read.
inline int64_t host_socket_limit(const char *name)
{
	std::ifstream file(std::format("/proc/sys/net/core/{}", name));
	int64_t limit = 0;
	if (!(file >> limit) || limit <= 0)
		throw std::runtime_error(std::format("cannot read /proc/sys/net/core/{}", name));
	return limit;
}

struct DeviceLinesOptions {
	// The frequency that the run's host cores hold, which its CPU is slowed against. 0: the one that the core's
	// costs were measured at.
	double host_ghz = 0;
	bool is_core_charged = true;  // there is a core line
};
// Where the device says no socket limits, they are this machine's.
inline std::vector<std::string> device_lines(const DeviceFacts &facts, const DeviceLinesOptions &options)
{
	std::vector<std::string> lines;
	if (facts.is_cpu_emulated()) {
		// how many ns more each ns of the host's work takes on the device
		const double ghz = options.host_ghz > 0 ? options.host_ghz : measured_core.host_ghz;
		lines.push_back(std::format("pad {:g} {:g} {:g}", std::max(0.0, ghz / facts.ops_ghz - 1),
			std::max(0.0, ghz / facts.other_ghz - 1), facts.memory_gbs));
		lines.push_back(std::format("cache_kib {}", facts.cache_kib));
		if (options.is_core_charged) {
			const CoreCosts core = make_core_costs(facts);
			lines.push_back(std::format("core {} {} {} {}", core.datagram_in_ns, core.datagram_out_ns,
				core.instruction_ps, core.message_instructions));
		}
	}
	lines.push_back(std::format("storage_mbs {:g}", facts.storage.rate_mbs));
	lines.push_back(std::format("storage_ms {:g}", facts.storage.latency_ms));
	lines.push_back(std::format("storage_gb {:g}", facts.storage.size_gb));
	const SocketLimits sockets = facts.socket_limits.is_given()
		? facts.socket_limits
		: SocketLimits{ host_socket_limit("rmem_max"), host_socket_limit("wmem_max") };
	lines.push_back(std::format("socket_max {} {}", sockets.max_receive_bytes, sockets.max_send_bytes));
	lines.push_back(std::format("memory {:g}", facts.memory_mib));
	lines.push_back(facts.graph_cap_mib ? std::format("graph_cap {:g}", *facts.graph_cap_mib) : "graph_cap none");
	const NetworkSpec network;
	lines.push_back(std::format("link_up_mbit {:g}", network.up_mbit));
	lines.push_back(std::format("link_down_mbit {:g}", network.down_mbit));
	lines.push_back(std::format("link_delay_ms {:g}", network.delay_ms));
	lines.push_back(std::format("link_jitter_ms {:g}", network.jitter_ms));
	lines.push_back(std::format("link_loss {:g}", network.loss));
	return lines;
}

}  // namespace device
