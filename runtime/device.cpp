#include "runtime/device.h"

#include <sys/prctl.h>

#include <algorithm>
#include <stdexcept>

using namespace device;

namespace runtime {

HostDevice::HostDevice(Loop &l, const device::CoreCosts &c, const device::StorageSpec &st)
	: shared(c, st),
	  loop(l)
{
	if (c.instruction_ps > 0 && !thread_counters().counts_instructions())
		throw std::runtime_error(
			"the device's core is charged the protocol's work by its instructions, and the host counts "
			"none of this thread's (kernel.perf_event_paranoid above 2)");
	// a charged core's turns are timed by the loop's timers: they wake when asked, not the kernel's timer slack
	// later
	if (charged())
		prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
}

bool HostDevice::free() const { return waiting.empty() && shared.free_at() <= device_ns(); }

void HostDevice::run(std::move_only_function<void()> f)
{
	if (free()) {
		turn(device_ns(), f);
		return;
	}
	waiting.emplace_back(device_ns(), std::move(f));
	drain();
}

// The events waiting, one after another while the core is free (each charges its own high work), each at the time the
// core was free for it; then a turn again when it is free once more
void HostDevice::drain()
{
	if (turn_set || waiting.empty())
		return;
	turn_set = true;
	loop.at(shared.free_at(), [this] {
		turn_set = false;
		while (!waiting.empty() && shared.free_at() <= device_ns()) {
			auto [since, f] = std::move(waiting.front());
			waiting.pop_front();
			counts.core_waited++;
			counts.core_wait_most_ns = std::max(counts.core_wait_most_ns, device_ns() - since);
			turn(std::max(since, shared.free_at()), f);
		}
		drain();
	});
}

uint64_t HostDevice::sent()
{
	if (!charged())
		return device_ns();
	if (in_turn && counts_work())
		charge_work();
	counts.core_out++;
	counts.core_out_ns += shared.costs.out;
	return shared.high(time(), shared.costs.out);
}

void HostDevice::charge_work()
{
	const uint64_t i = thread_instructions(), n = i > mark ? i - mark : 0, w = shared.costs.of(n);
	mark = i;
	counts.core_instructions += n;
	counts.core_work_ns += w;
	if (w > 0)
		shared.high(time(), w);
}

}  // namespace runtime
