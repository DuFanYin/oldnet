#include "simulator/cluster/machine.h"

#include <algorithm>

#include "simulator/cluster/fake_model.h"

using namespace device;
using namespace protocol;

namespace simulator {

Machine::Machine(World &w_, int id_) : w(w_), id(id_), cb(mix64(w_.seed, 0x636200000000ULL + (uint64_t)id_))
{
}

bool Machine::knows(int requester) const
{
	return std::find(requesters_known.begin(), requesters_known.end(), requester) != requesters_known.end();
}

void Machine::later_for(uint64_t dt, std::function<void()> fn)
{
	w.push(w.now + dt, EventKind::device_call, id, life, w.keep(std::move(fn)));
}

void Machine::on_call(uint64_t at_life, uint32_t slot)
{
	std::function<void()> fn = w.take(slot);
	if (life != at_life || power == Power::off)
		return;
	if (power == Power::stopped)
		on_resume.push_back(std::move(fn));
	else
		fn();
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

void Machine::answer(std::function<void(Node &)> fn)
{
	const uint64_t dt = w.host.model.cb_ms > 0 ? (uint64_t)(w.host.model.cb_ms * 1e6 * cb.uniform()) : 0;
	later_for(dt, [this, fn = std::move(fn)]() mutable { protocol_call([this, fn = std::move(fn)] { fn(*protocol); }); });
}

void Machine::to_protocol(Pending &&p)
{
	if (core_free()) {
		run(std::move(p));
		w.after_event(*this);
		return;
	}
	for_core.push_back(std::move(p));
	drain_core();
}

void Machine::drain_core()
{
	if (core_turn || for_core.empty() || power != Power::up)
		return;
	core_turn = true;
	w.push(std::max(w.now, core.free_at()), EventKind::core_turn, id, life);
}

// the inputs waiting, while the core is free when each comes; then a turn when it is free again
void Machine::on_core_turn(uint64_t at_life)
{
	if (life != at_life)
		return;
	core_turn = false;
	while (!for_core.empty() && power == Power::up && core.free_at() <= w.now) {
		Pending p = std::move(for_core.front());
		for_core.pop_front();
		run(std::move(p));
		w.after_event(*this);
	}
	drain_core();
}

// a tick in its turn of the core (none while stopped)
void Machine::on_tick(uint64_t at_life)
{
	if (life != at_life || power == Power::off)
		return;
	if (power == Power::up)
		to_protocol(Pending{ Input::tick, 0, {}, {} });
	w.push(w.now + protocol->tick_ns(), EventKind::tick, id, life);
}

void Machine::on_wake(uint64_t at_life)
{
	if (life != at_life || power == Power::off)
		return;
	if (power == Power::stopped)
		on_resume.push_back([this] { to_protocol(Pending{ Input::wake, 0, {}, {} }); });
	else
		to_protocol(Pending{ Input::wake, 0, {}, {} });
}

void Machine::run(Pending &&p)
{
	switch (p.kind) {
	case Input::message:
		take_message(p.to, std::move(p.m));
		break;
	case Input::tick: {
		charge_work(w.host.model.work.tick);
		w.mix(0x7c ^ (uint64_t)id);
		InProtocol in(*this, Input::tick);
		protocol->tick(w.now);
		roles->tick(w.now);
		break;
	}
	case Input::wake: {	// at a decision's time a tick, counted as one; else the link up's queue going on
		const bool ticks = protocol->ticks_when_woken(w.now);
		charge_work(ticks ? w.host.model.work.tick : w.host.model.work.wake);
		InProtocol in(*this, ticks ? Input::tick : Input::wake);
		protocol->woken(w.now);
		break;
	}
	case Input::call: {
		charge_work(w.host.model.work.call);
		InProtocol in(*this, Input::call);
		p.fn();
		break;
	}
	}
}

void Machine::count_to()
{
	const device::ThreadCounters::Reading r = w.counters->read();
	for (Work *k : { &work[(size_t)counting], counting == Input::message ? &by_message[counting_message] : nullptr })
		if (k) {
			k->instructions += r.instructions - mark.instructions;
			k->cycles += r.cycles - mark.cycles;
		}
}

Machine::InProtocol::InProtocol(Machine &m_, Input kind_, uint16_t message) : m(m_), kind(kind_)
{
	if (!m.w.counters || m.inside++ > 0)
		return;
	m.counting = kind;
	m.counting_message = message;
	m.work[(size_t)kind].inputs++;
	if (kind == Input::message)
		m.by_message[message].inputs++;
	m.mark = m.w.counters->read();
}

Machine::InProtocol::~InProtocol()
{
	if (m.w.counters && --m.inside == 0)
		m.count_to();
}

Machine::Outside::Outside(Machine &m_) : m(m_)
{
	if (m.w.counters && m.inside > 0 && m.outside++ == 0)
		m.count_to();
}

Machine::Outside::~Outside()
{
	if (m.w.counters && m.inside > 0 && --m.outside == 0)
		m.mark = m.w.counters->read();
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
	core = CoreTimeline{};
	for_core.clear();
	core_turn = false;
}

}	// namespace simulator
