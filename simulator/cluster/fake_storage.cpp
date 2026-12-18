// A node's checkpoints, as the runtime's storage keeps them (runtime/node/disk_storage.h): put, one is read from memory until
// the storage has written it; refused while others wait and it would take them past checkpoints_unwritten_max (of the
// layout's store and the largest KV cache: checkpoint_most);
// what is not written is lost with the process; dropped, it goes at once. It does one thing at a time, each in its turn
// on the device's storage (Machine::storage_use: SimulationConfig::device's latency and its bytes at its rate): a read
// (those asked go first), or else the next write; the protocol is told of a read when it is done, off its loop (checkpoint_read_done),
// one from memory at once after. No storage (neither): written and read at once, none lost.
#include "simulator/cluster/fake_storage.h"

#include <memory>

using namespace device;
using namespace protocol;

namespace simulator {

bool FakeStorage::put(const CheckpointKey &k, std::vector<char> &&d, uint64_t t, size_t most)
{
	auto it = unwritten.find(k);
	const size_t others = unwritten_bytes - (it != unwritten.end() ? it->second.data.size() : 0);
	if (others > 0 && others + d.size() > most)
		return false;
	const uint64_t id = ++puts;
	unwritten_bytes = others + d.size();
	unwritten[k] = UnwrittenCheckpoint{ std::move(d), t, id };
	writes.push_back({ k, id });
	return true;
}

void FakeStorage::drop(const CheckpointKey &k)
{
	auto u = unwritten.find(k);
	if (u != unwritten.end()) {
		unwritten_bytes -= u->second.data.size();
		unwritten.erase(u);
	}
	flash.erase(k);
}

bool FakeStorage::written(const CheckpointKey &k, uint64_t id)
{
	auto v = unwritten.find(k);
	if (v == unwritten.end() || v->second.id != id)
		return false;
	unwritten_bytes -= v->second.data.size();
	flash[k] = { std::move(v->second.data), v->second.t };
	unwritten.erase(v);
	return true;
}

size_t FakeStorage::lose_unwritten()
{
	const size_t n = unwritten.size();
	unwritten.clear();
	unwritten_bytes = 0;
	writes.clear();
	reads.clear();
	busy = false;
	return n;
}

bool FakeStorage::checkpoint_put(uint32_t request_id, int shard, int32_t step, std::vector<char> &&d)
{
	const CheckpointKey k{ request_id, shard, step };
	if (!w.host.device.storage.on()) {
		flash[k] = { std::move(d), w.now };
		m.later_for(0, [this, k] {
			m.to_protocol([this, k] { m.protocol->checkpoint_written(w.now, std::get<0>(k), std::get<1>(k), std::get<2>(k)); });
		});
		return true;
	}
	if (!put(k, std::move(d), w.now, checkpoints_unwritten_max(w.layout.store, w.checkpoint_most()))) {
		w.checkpoints_refused++;
		return false;
	}
	next();
	return true;
}

bool FakeStorage::checkpoint_room(size_t incoming, size_t bytes) const
{
	if (!w.host.device.storage.on())
		return true;
	const size_t before = unwritten_bytes + incoming;
	return before == 0 || before + bytes <= checkpoints_unwritten_max(w.layout.store, w.checkpoint_most());
}

void FakeStorage::checkpoint_read(uint32_t request_id, int shard, int32_t step)
{
	const CheckpointKey k{ request_id, shard, step };
	auto u = unwritten.find(k);
	if (u == unwritten.end() && w.host.device.storage.on()) {
		reads.push_back(k);
		next();
		return;
	}
	auto f = flash.find(k);
	const bool ok = u != unwritten.end() || f != flash.end();
	auto data = std::make_shared<std::vector<char>>(u != unwritten.end() ? u->second.data : ok ? f->second.first : std::vector<char>());
	m.later_for(0, [this, k, ok, data] {
		m.to_protocol([this, k, ok, data] {
			m.protocol->checkpoint_read_done(w.now, std::get<0>(k), std::get<1>(k), std::get<2>(k), ok, std::move(*data));
		});
	});
}

void FakeStorage::checkpoint_drop(uint32_t request_id, int shard, int32_t step)
{
	drop(CheckpointKey{ request_id, shard, step });
}

void FakeStorage::incarnation_put(uint32_t v)
{
	m.incarnation = v;
	w.incarnations_learnt++;
}

void FakeStorage::next()
{
	if (busy)
		return;
	if (!reads.empty()) {
		const CheckpointKey k = reads.front();
		reads.pop_front();
		auto f = flash.find(k);
		const uint64_t dt = w.host.device.storage.ns(1, f != flash.end() ? f->second.first.size() : 0);
		busy = true;
		w.read_back_ns += dt;
		m.storage_use(dt, [this, k] {
			busy = false;
			auto f = flash.find(k);	// as the storage has it now
			const bool ok = f != flash.end();
			auto data = std::make_shared<std::vector<char>>(ok ? f->second.first : std::vector<char>());
			m.to_protocol([this, k, ok, data] {
				m.protocol->checkpoint_read_done(w.now, std::get<0>(k), std::get<1>(k), std::get<2>(k), ok, std::move(*data));
			});
			next();
		});
		return;
	}
	while (!writes.empty()) {
		const auto [k, no] = writes.front();
		writes.pop_front();
		auto u = unwritten.find(k);
		if (u == unwritten.end() || u->second.id != no)	// dropped, or put again
			continue;
		busy = true;
		m.storage_use(w.host.device.storage.ns(1, u->second.data.size()), [this, k = k, no = no] {
			busy = false;
			if (written(k, no))
				m.to_protocol([this, k] { m.protocol->checkpoint_written(w.now, std::get<0>(k), std::get<1>(k), std::get<2>(k)); });
			next();
		});
		return;
	}
}

}	// namespace simulator
