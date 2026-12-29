// Tests of a device's lines of a plan (device/device_lines.h). That a plan of them has the device: run_plan_test.cpp.
#include "device/device_lines.h"

#include <string>
#include <vector>

#include "tests/check.h"

using namespace device;

// The device's lines slow it against the frequency that the run's host holds. What the core is charged does not depend
// on that frequency: the kernel's work is as it was measured, and the protocol's is its cycles at the device's clock.
TEST(device_lines_slow_the_cpu_against_the_hosts_clock_and_charge_the_core_the_same)
{
	const DeviceFacts &duo = *find_device("duo256m");
	const std::vector<std::string> link = { "link_up_mbit 20", "link_down_mbit 100", "link_delay_ms 20",
		"link_jitter_ms 2", "link_loss 0.001" };
	std::vector<std::string> lines = { "pad 20.9504 20.9504 0.5", "cache_kib 2048", "core 23926 10536 3200 0",
		"storage_mbs 20", "storage_ms 0.5", "storage_gb 32", "socket_max 4194304 4194304", "memory 200",
		"graph_cap 16" };
	lines.insert(lines.end(), link.begin(), link.end());
	CHECK(device_lines(duo, {}) == lines);
	std::vector<std::string> at_4_5_ghz = lines, without_core = lines;
	at_4_5_ghz[0] = "pad 17 17 0.5";
	CHECK(device_lines(duo, { .host_ghz = 4.5 }) == at_4_5_ghz);
	without_core.erase(without_core.begin() + 2);
	CHECK(device_lines(duo, { .is_core_charged = false }) == without_core);
	// Of the host itself the CPU is not emulated, and the socket limits are the machine's.
	const std::vector<std::string> host = device_lines(*find_device("host"), {});
	CHECK(host.size() == 6 + link.size() && host[0] == "storage_mbs 0" && host[2] == "storage_gb 0" &&
		host[3].starts_with("socket_max ") && host[4] == "memory 4096" && host[5] == "graph_cap none");
	CHECK(!find_device("pi5"));
}
