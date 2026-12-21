#include "simulator/cluster/storage.h"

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
	unwritten[k] = Unwritten{ std::move(d), t, id };
	writes.push_back({ k, id });
	return true;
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
	range_reads.clear();
	range_writes.clear();
	rows_reads.clear();
	busy = false;
	return n;
}

bool FakeStorage::checkpoint_put(uint32_t request_id, int shard, int32_t step, std::vector<char> &&d)
{
	Machine::Outside o(m);
	const CheckpointKey k{ request_id, shard, step };
	if (!w.host.device.storage.on()) {
		flash[k] = { std::move(d), w.now };
		m.later_for(0, [this, k] { m.protocol_call([this, k] { m.device->node.checkpoint_written(w.now, std::get<0>(k), std::get<1>(k), std::get<2>(k)); }); });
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
	Machine::Outside o(m);
	if (!w.host.device.storage.on())
		return true;
	const size_t before = unwritten_bytes + incoming;
	return before == 0 || before + bytes <= checkpoints_unwritten_max(w.layout.store, w.checkpoint_most());
}

void FakeStorage::read_done(const CheckpointKey &k, bool ok, std::vector<char> &&data)
{
	auto d = std::make_shared<std::vector<char>>(std::move(data));
	m.protocol_call([this, k, ok, d] { m.device->node.checkpoint_read_done(w.now, std::get<0>(k), std::get<1>(k), std::get<2>(k), ok, std::move(*d)); });
}

// one in memory (or with no storage) is read at once, off the node's loop; one written waits its turn
void FakeStorage::checkpoint_read(uint32_t request_id, int shard, int32_t step)
{
	Machine::Outside o(m);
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
	m.later_for(0, [this, k, ok, data] { read_done(k, ok, std::move(*data)); });
}

void FakeStorage::checkpoint_drop(uint32_t request_id, int shard, int32_t step)
{
	Machine::Outside o(m);
	const CheckpointKey k{ request_id, shard, step };
	if (auto u = unwritten.find(k); u != unwritten.end()) {
		unwritten_bytes -= u->second.data.size();
		unwritten.erase(u);
	}
	flash.erase(k);
}

void FakeStorage::range_read_done(const Range &g)
{
	const bool ok = shards.count(g.shard) > 0;
	auto d = std::make_shared<std::vector<char>>(ok ? g.bytes : 0, (char)(g.shard * 31 + g.range));
	m.protocol_call([this, g, ok, d] { m.device->node.shard_read_done(w.now, g.shard, g.range, ok, std::move(*d)); });
}

void FakeStorage::range_written(const Range &g)
{
	m.protocol_call([this, g] { m.device->node.shard_written(w.now, g.shard, g.range); });
}

// a step's rows of the tables, as many as T tokens' are, the same bytes on every node that holds them
void FakeStorage::rows_read_done(const RowsRead &r)
{
	auto d = std::make_shared<std::vector<char>>(w.host.model.rows_bytes(r.T), (char)(r.g * 7 + r.step));
	m.protocol_call([this, r, d] { m.device->node.rows_read_done(w.now, r.request_id, r.g, r.step, true, std::move(*d)); });
}

// with no storage, at once, off the node's loop; else in its turn, a read a row
void FakeStorage::rows_read(uint32_t request_id, int g, int32_t step, int T, std::vector<int32_t> &&)
{
	Machine::Outside o(m);
	const RowsRead r{ request_id, g, step, T };
	if (!w.host.device.storage.on()) {
		m.later_for(0, [this, r] { rows_read_done(r); });
		return;
	}
	rows_reads.push_back(r);
	next();
}

// with no storage, at once, off the node's loop; else in its turn
void FakeStorage::shard_read(int shard, int range, uint64_t, size_t bytes)
{
	Machine::Outside o(m);
	const Range g{ shard, range, bytes };
	if (!w.host.device.storage.on()) {
		m.later_for(0, [this, g] { range_read_done(g); });
		return;
	}
	range_reads.push_back(g);
	next();
}

void FakeStorage::shard_write(int shard, int range, uint64_t, std::vector<char> &&data)
{
	Machine::Outside o(m);
	const Range g{ shard, range, data.size() };
	if (!w.host.device.storage.on()) {
		m.later_for(0, [this, g] { range_written(g); });
		return;
	}
	range_writes.push_back(g);
	next();
}

void FakeStorage::shard_stored(int shard)
{
	shards.insert(shard);
}

void FakeStorage::incarnation_put(uint32_t v)
{
	Machine::Outside o(m);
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
			auto f = flash.find(k);		// as the storage has it now
			read_done(k, f != flash.end(), f != flash.end() ? std::vector<char>(f->second.first) : std::vector<char>());
			next();
		});
		return;
	}
	if (!rows_reads.empty()) {	// a step waits for them
		const RowsRead r = rows_reads.front();
		rows_reads.pop_front();
		busy = true;
		m.storage_use(w.host.device.storage.ns(w.host.model.rows_of(r.T), w.host.model.rows_bytes(r.T)), [this, r] {
			busy = false;
			rows_read_done(r);
			next();
		});
		return;
	}
	for (std::deque<Range> *q : { &range_reads, &range_writes })
		if (!q->empty()) {
			const Range g = q->front();
			const bool read = q == &range_reads;
			q->pop_front();
			busy = true;
			m.storage_use(w.host.device.storage.ns(1, g.bytes), [this, g, read] {
				busy = false;
				if (read)
					range_read_done(g);
				else
					range_written(g);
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
				m.protocol_call([this, k] { m.device->node.checkpoint_written(w.now, std::get<0>(k), std::get<1>(k), std::get<2>(k)); });
			next();
		});
		return;
	}
}

}	// namespace simulator
