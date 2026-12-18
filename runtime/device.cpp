#include "runtime/device.h"

#include <algorithm>

using namespace device;

namespace runtime {

HostDevice::HostDevice(Loop &l, const device::CoreCosts &c, const device::StorageSpec &st)
	: shared(c, st), loop(l), last_tick(device_ns())
{
}

bool HostDevice::free() const
{
	return waiting.empty() && shared.free_at() <= device_ns();
}

void HostDevice::run(std::function<void()> f)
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
	counts.core_out++;
	counts.core_out_ns += shared.costs.out;
	return shared.high(time(), shared.costs.out);
}

void HostDevice::ticked(uint64_t tick_ns)
{
	if (!charged())
		return;
	const uint64_t t = time(), lived = t > last_tick ? std::min(t - last_tick, 2 * tick_ns) : 0;
	last_tick = std::max(last_tick, t);
	const uint64_t w = shared.costs.per_s * lived / 1000000000ULL;
	shared.high(t, w);
	counts.core_tick_ns += w;
}

}	// namespace runtime
