#include "simulator/node/machine.h"

#include <algorithm>

#include "simulator/model/fake_model.h"

using namespace device;
using namespace protocol;

namespace simulator {

Machine::Machine(SimulationEnvironment &env_, int id_)
	: env(env_), id(id_), cb(mix64(env_.seed, 0x636200000000ULL + (uint64_t)id_)), storage(device::storage_piece_ns(env_.config.device.storage)), meter(env_)
{
}

bool Machine::knows(int requester) const
{
	return std::find(requesters_known.begin(), requesters_known.end(), requester) != requesters_known.end();
}

void Machine::later_for(uint64_t dt, std::function<void()> fn)
{
	env.queue.push(env.queue.now + dt, EventKind::device_call, id, life, env.queue.keep(std::move(fn)));
}

void Machine::on_call(uint64_t at_life, uint32_t slot)
{
	std::function<void()> fn = env.queue.take(slot);
	if (life != at_life || power == Power::off)
		return;
	if (power == Power::stopped)
		on_resume.push_back(std::move(fn));
	else
		fn();
}

uint64_t Machine::storage_ask(device::StorageTier tier, std::function<uint64_t()> start, std::function<void()> done)
{
	const uint64_t id = storage.push(tier, env.queue.now);
	if (!env.config.device.storage.on()) {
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
	const std::optional<device::StorageQueue::Next> n = storage.next(env.queue.now, storage_free);
	if (!n)
		return;
	if (n->at > env.queue.now) {
		if (!storage_wake || n->at < storage_wake) {
			storage_wake = n->at;
			later_for(n->at - env.queue.now, [this, at = n->at] {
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
	storage_waited_ns += storage.counts().waited_ns - waited;
	storage_free = p.end;
	std::function<void()> done;
	if (p.last) {
		done = std::move(c.done);
		storage_calls.erase(n->id);
	}
	storage_running = true;
	// (the storage goes on while the process is stopped: a piece that ended meanwhile is done at once)
	later_for(p.end > env.queue.now ? p.end - env.queue.now : 0, [this, done = std::move(done)] {
		storage_running = false;
		if (done)
			done();
		storage_next();
	});
}

void Machine::answer(std::function<void(Node &)> fn)
{
	const uint64_t dt = env.config.model.cb_ms > 0 ? (uint64_t)(env.config.model.cb_ms * 1e6 * cb.uniform()) : 0;
	later_for(dt, [this, fn = std::move(fn)]() mutable { protocol_call([this, fn = std::move(fn)] { fn(*node); }); });
}

void Machine::to_protocol(Pending &&p)
{
	if (core_free()) {
		run(std::move(p));
		if (after_input)
			after_input();
		return;
	}
	p.at = env.queue.now;
	for_core.push_back(std::move(p));
	drain_core();
}

void Machine::drain_core()
{
	if (core_turn || for_core.empty() || power != Power::up)
		return;
	core_turn = true;
	env.queue.push(std::max(env.queue.now, core.free_at()), EventKind::core_turn, id, life);
}

// the inputs waiting, while the core is free when each comes; then a turn when it is free again
void Machine::on_core_turn(uint64_t at_life)
{
	if (life != at_life)
		return;
	core_turn = false;
	while (!for_core.empty() && power == Power::up && core.free_at() <= env.queue.now) {
		Pending p = std::move(for_core.front());
		for_core.pop_front();
		waited_n++;
		waited_ns += env.queue.now - p.at;
		waited_most = std::max(waited_most, env.queue.now - p.at);
		run(std::move(p));
		if (after_input)
			after_input();
	}
	drain_core();
}

// a tick in its turn of the core (none while stopped)
void Machine::on_tick(uint64_t at_life)
{
	if (life != at_life || power == Power::off)
		return;
	if (power == Power::up)
		to_protocol(Pending{ WorkMeter::Input::tick, -1, {}, {} });
	env.queue.push(env.queue.now + node->tick_ns(), EventKind::tick, id, life);
}

void Machine::run(Pending &&p)
{
	switch (p.kind) {
	case WorkMeter::Input::message:
	case WorkMeter::Input::piece:
	case WorkMeter::Input::bulk: {	// the kernel's work on it, the protocol's (a piece alone its own, by what it is of)
		const ProtocolWork &w = env.config.model.work;
		charge(env.config.device.core.in);
		charge_work(p.kind == WorkMeter::Input::message ? w.message : p.kind == WorkMeter::Input::piece ? w.piece_in : w.bulk_in);
		env.record.mix((uint64_t)id << 32 ^ (uint64_t)(uint32_t)p.from << 8 ^ p.d.size());
		WorkMeter::InProtocol in(meter, p.kind);
		node->input(clock(), Arrived{ p.from, std::move(p.d) });
		break;
	}
	case WorkMeter::Input::tick: {
		charge_work(env.config.model.work.tick);
		env.record.mix(0x7c ^ (uint64_t)id);
		WorkMeter::InProtocol in(meter, WorkMeter::Input::tick);
		node->input(clock(), Due{});
		break;
	}
	case WorkMeter::Input::call: {
		charge_work(env.config.model.work.call);
		WorkMeter::InProtocol in(meter, WorkMeter::Input::call);
		p.fn();
		break;
	}
	case WorkMeter::Input::noted: {
		charge_work(env.config.model.work.noted);
		WorkMeter::InProtocol in(meter, WorkMeter::Input::noted);
		p.fn();
		break;
	}
	case WorkMeter::Input::link: {	// its work is that of the pieces it gives (sends)
		link_call = 0;	// asked anew from here on (link_wanted)
		WorkMeter::InProtocol in(meter, WorkMeter::Input::link);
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
	const uint64_t t = std::max(world_time(at), env.queue.now);
	if (link_call && link_call_life == life && link_call <= t)
		return;
	link_call = t;
	link_call_life = life;
	later_for(t - env.queue.now, [this, t] {
		if (link_call == t && link_call_life == life)	// not asked for an earlier time since
			to_protocol(Pending{ WorkMeter::Input::link, -1, {}, {} });
	});
}

uint64_t Machine::sends(bool bulk)
{
	if (bulk) {
		charge_work(env.config.model.work.bulk_out);
		meter.gave_bulk();
	}
	return charge(env.config.device.core.out);
}

void Machine::core_anew()
{
	core = CoreTimeline{};
	for_core.clear();
	core_turn = false;
}

}	// namespace simulator
