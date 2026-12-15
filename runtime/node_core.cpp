#include "runtime/node_core.h"

#include <algorithm>

namespace runtime {

NodeCore::NodeCore(Loop &l, const base::CoreCosts &c) : shared(c), loop(l), last_tick(now_ns())
{
}

bool NodeCore::free() const
{
	return waiting.empty() && shared.free_at() <= now_ns();
}

void NodeCore::run(std::function<void()> f)
{
	if (free()) {
		turn(now_ns(), f);
		return;
	}
	waiting.emplace_back(now_ns(), std::move(f));
	drain();
}

// The events waiting, one after another while the core is free (each charges its own high work), each at the time the
// core was free for it; then a turn again when it is free once more
void NodeCore::drain()
{
	if (turn_set || waiting.empty())
		return;
	turn_set = true;
	loop.at(shared.free_at(), [this] {
		turn_set = false;
		while (!waiting.empty() && shared.free_at() <= now_ns()) {
			auto [since, f] = std::move(waiting.front());
			waiting.pop_front();
			counts.core_waited++;
			counts.core_wait_most_ns = std::max(counts.core_wait_most_ns, now_ns() - since);
			turn(std::max(since, shared.free_at()), f);
		}
		drain();
	});
}

uint64_t NodeCore::sent()
{
	counts.core_out++;
	counts.core_out_ns += shared.costs.out;
	return shared.high(time(), shared.costs.out);
}

void NodeCore::ticked(uint64_t tick_ns)
{
	const uint64_t t = time(), lived = t > last_tick ? std::min(t - last_tick, 2 * tick_ns) : 0;
	last_tick = std::max(last_tick, t);
	const uint64_t w = shared.costs.per_s * lived / 1000000000ULL;
	shared.high(t, w);
	counts.core_tick_ns += w;
}

}	// namespace runtime
