// Tests of what work costs the host (runtime/emulated/host_meter.h).
#include "runtime/emulated/host_meter.h"

#include <print>

#include "device/clock.h"
#include "tests/check.h"
#include "tests/runtime/emulated/harness.h"

// A small device is charged by the instructions that the host retires. This thread's are counted: the kernel lets a
// process count its own (kernel.perf_event_paranoid 2 or less).
TEST(host_meter_counts_this_threads_instructions)
{
	if (!thread_counters().can_count_instructions())
		std::println(
			stderr, "this thread's instructions are not counted (kernel.perf_event_paranoid above 2?)");
	CHECK(thread_counters().can_count_instructions());
	HostMeter meter;
	meter.restart();
	retire(1000000);
	const HostMeter::Spent spent = meter.spent();
	CHECK(spent.instructions >= 1000000 && spent.instructions < 1100000 && spent.cpu_ns > 0);
}
