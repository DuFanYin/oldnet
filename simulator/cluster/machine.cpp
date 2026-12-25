#include "simulator/cluster/machine.h"

#include <algorithm>
#include <bit>

#include "simulator/cluster/fake_model.h"

using namespace device;
using namespace protocol;

namespace simulator {

Machine::Machine(World &w_, int id_)
	: w(w_), id(id_), cb(mix64(w_.seed, 0x636200000000ULL + (uint64_t)id_)), storage(device::storage_piece_ns(w_.host.device.storage))
{
}

bool Machine::knows(int requester) const
{
	return std::find(requesters_known.begin(), requesters_known.end(), requester) != requesters_known.end();
}

void Machine::later_for(uint64_t dt, std::function<void()> fn)
{
	w.queue.push(w.queue.now + dt, EventKind::device_call, id, life, w.queue.keep(std::move(fn)));
}

void Machine::on_call(uint64_t at_life, uint32_t slot)
{
	std::function<void()> fn = w.queue.take(slot);
	if (life != at_life || power == Power::off)
		return;
	if (power == Power::stopped)
		on_resume.push_back(std::move(fn));
	else
		fn();
}

uint64_t Machine::storage_ask(device::StorageTier tier, std::function<uint64_t()> start, std::function<void()> done)
{
	const uint64_t id = storage.push(tier, w.queue.now);
	if (!w.host.device.storage.on()) {
		storage.cancel(id);
		later_for(0, [start = std::move(start), done = std::move(done)] {
			start();
			done();
		});
		return id;
	}
	storage_calls[id] = StorageCalls{ std::move(start), std::move(done) };
	storage_next();
	return id;
}

void Machine::storage_cancel(uint64_t id)
{
	storage.cancel(id);
	storage_calls.erase(id);
}

void Machine::storage_lost()
{
	storage.clear();
	storage_calls.clear();
	storage_running = false;
	storage_wake = 0;
}

// the next piece, once the storage is free: of the request the queue says, when it may start
void Machine::storage_next()
{
	if (storage_running)
		return;
	const std::optional<device::StorageQueue::Next> n = storage.next(w.queue.now, storage_free);
	if (!n)
		return;
	if (n->at > w.queue.now) {
		if (!storage_wake || n->at < storage_wake) {
			storage_wake = n->at;
			later_for(n->at - w.queue.now, [this, at = n->at] {
				if (storage_wake == at)
					storage_wake = 0;
				storage_next();
			});
		}
		return;
	}
	StorageCalls &c = storage_calls[n->id];
	if (!n->begun)
		storage.begin(n->id, c.start ? c.start() : 0);
	const uint64_t waited = storage.counts().waited_ns;
	const device::StorageQueue::Piece p = storage.piece(n->id, n->at);
	w.storage_waited_ns += storage.counts().waited_ns - waited;
	storage_free = p.end;
	std::function<void()> done;
	if (p.last) {
		done = std::move(c.done);
		storage_calls.erase(n->id);
	}
	storage_running = true;
	later_for(p.end - w.queue.now, [this, done = std::move(done)] {
		storage_running = false;
		if (done)
			done();
		storage_next();
	});
}

void Machine::answer(std::function<void(Node &)> fn)
{
	const uint64_t dt = w.host.model.cb_ms > 0 ? (uint64_t)(w.host.model.cb_ms * 1e6 * cb.uniform()) : 0;
	later_for(dt, [this, fn = std::move(fn)]() mutable { protocol_call([this, fn = std::move(fn)] { fn(*node); }); });
}

void Machine::to_protocol(Pending &&p)
{
	if (core_free()) {
		run(std::move(p));
		if (w.after_event)
			w.after_event(*this);
		return;
	}
	p.at = w.queue.now;
	for_core.push_back(std::move(p));
	drain_core();
}

void Machine::drain_core()
{
	if (core_turn || for_core.empty() || power != Power::up)
		return;
	core_turn = true;
	w.queue.push(std::max(w.queue.now, core.free_at()), EventKind::core_turn, id, life);
}

// the inputs waiting, while the core is free when each comes; then a turn when it is free again
void Machine::on_core_turn(uint64_t at_life)
{
	if (life != at_life)
		return;
	core_turn = false;
	while (!for_core.empty() && power == Power::up && core.free_at() <= w.queue.now) {
		Pending p = std::move(for_core.front());
		for_core.pop_front();
		waited_n++;
		waited_ns += w.queue.now - p.at;
		waited_most = std::max(waited_most, w.queue.now - p.at);
		run(std::move(p));
		if (w.after_event)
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
		to_protocol(Pending{ Input::tick, -1, {}, {} });
	w.queue.push(w.queue.now + node->tick_ns(), EventKind::tick, id, life);
}

void Machine::run(Pending &&p)
{
	switch (p.kind) {
	case Input::message:
	case Input::bulk:
		take_message(p.from, std::move(p.d));
		break;
	case Input::tick: {
		charge_work(w.host.model.work.tick);
		w.mix(0x7c ^ (uint64_t)id);
		InProtocol in(*this, Input::tick);
		node->input(clock(), Due{});
		break;
	}
	case Input::call: {
		charge_work(w.host.model.work.call);
		InProtocol in(*this, Input::call);
		p.fn();
		break;
	}
	case Input::link: {	// its work is that of the pieces it gives (sends)
		link_call = 0;	// asked anew from here on (link_wanted)
		InProtocol in(*this, Input::link);
		node->input(clock(), Due{ Due::Of::link });
		break;
	}
	}
	link_wanted();
}

void Machine::link_wanted()
{
	const uint64_t at = node ? node->link_free_at() : 0;
	if (!at)
		return;
	const uint64_t t = std::max(world_time(at), w.queue.now);
	if (link_call && link_call_life == life && link_call <= t)
		return;
	link_call = t;
	link_call_life = life;
	later_for(t - w.queue.now, [this, t] {
		if (link_call == t && link_call_life == life)	// not asked for an earlier time since
			to_protocol(Pending{ Input::link, -1, {}, {} });
	});
}

void Machine::count_to()
{
	const device::ThreadCounters::Reading r = w.counters->read();
	work[(size_t)counting].instructions += r.instructions - mark.instructions;
	work[(size_t)counting].cycles += r.cycles - mark.cycles;
}

Machine::InProtocol::InProtocol(Machine &m_, Input kind_) : m(m_), kind(kind_)
{
	if (!m.w.counters || m.inside++ > 0)
		return;
	m.counting = kind;
	m.work[(size_t)kind].inputs++;
	m.input_from = m.work[(size_t)kind].instructions;
	m.mark = m.w.counters->read();
}

Machine::InProtocol::~InProtocol()
{
	if (!m.w.counters || --m.inside > 0)
		return;
	m.count_to();
	Work &k = m.work[(size_t)m.counting];
	const uint64_t n = k.instructions - m.input_from;
	k.most = std::max(k.most, n);
	uint64_t *s = m.spread[(size_t)m.counting][std::min(std::bit_width(n), octaves) - (n > 0)];
	s[0]++;
	s[1] += n;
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

uint64_t Machine::sends(bool bulk)
{
	if (bulk) {
		charge_work(w.host.model.work.bulk_out);
		if (inside > 0)
			work[(size_t)counting].given++;
	}
	return charge(w.host.device.core.out);
}

void Machine::core_anew()
{
	core = CoreTimeline{};
	for_core.clear();
	core_turn = false;
}

}	// namespace simulator
