#include "simulator/cluster/machine.h"

#include <algorithm>

using namespace device;
using namespace protocol;

namespace simulator {

Machine::Machine(SimulationEnvironment &w_, int id_) : w(w_), id(id_), cb(mix64(w_.seed, 0x636200000000ULL + (uint64_t)id_))
{
}

void Machine::storage_use(uint64_t ns, std::function<void()> fn)
{
	if (ns == 0) {
		later_for(0, std::move(fn));
		return;
	}
	const uint64_t piece = storage_piece_ns(w.host.device.storage), p = piece ? std::min(ns, piece) : ns;
	storage.forget(w.now);
	const uint64_t end = storage.reserve(w.now, p);
	w.storage_waited_ns += end - p - w.now;
	later_for(end - w.now, [this, left = ns - p, fn = std::move(fn)]() mutable {
		if (left)
			storage_use(left, std::move(fn));
		else
			fn();
	});
}

uint64_t Machine::storage_reserve(uint64_t t, uint64_t ns)
{
	storage.forget(w.now);
	const uint64_t end = storage.reserve_pieces(t, ns, storage_piece_ns(w.host.device.storage));
	w.storage_waited_ns += end - t - ns;
	return end;
}

void Machine::later_for(uint64_t dt, std::function<void()> fn)
{
	const uint64_t at_life = life;
	w.at(w.now + dt, [this, at_life, fn = std::move(fn)]() mutable {
		if (life != at_life || power == Power::off)
			return;
		if (power == Power::stopped)
			on_resume.push_back(std::move(fn));
		else
			fn();
	});
}

void Machine::answer(std::function<void(Node &)> fn)
{
	const uint64_t dt = w.host.model.cb_ms > 0 ? (uint64_t)(w.host.model.cb_ms * 1e6 * cb.uniform()) : 0;
	later_for(dt, [this, fn = std::move(fn)] { to_protocol([this, fn] { fn(*protocol); }); });
}

void Machine::to_protocol(std::function<void()> fn)
{
	if (core_free()) {
		fn();
		w.after_event(*this);
		return;
	}
	for_core.push_back(std::move(fn));
	drain_core();
}

// One event a turn of the core, as long as the core is free when it comes (each charges its own high work); then a turn
// at the time the core is free again
void Machine::drain_core()
{
	if (core_drain || for_core.empty() || power != Power::up)
		return;
	core_drain = true;
	const uint64_t at_life = life;
	w.at(std::max(w.now, core.free_at()), [this, at_life] {
		if (life != at_life)
			return;
		core_drain = false;
		while (!for_core.empty() && power == Power::up && core.free_at() <= w.now) {
			std::function<void()> fn = std::move(for_core.front());
			for_core.pop_front();
			fn();
			w.after_event(*this);
		}
		drain_core();
	});
}

uint64_t Machine::sends(size_t n)
{
	uint64_t first = w.now;
	for (size_t k = 0; k < n; k++) {
		const uint64_t e = charge(w.host.device.core.out);
		if (k == 0)
			first = e;
	}
	return first;
}

void Machine::core_anew()
{
	core = device::CoreTimeline{};
	for_core.clear();
	core_drain = false;
	ticked = w.now;
}

}	// namespace simulator
