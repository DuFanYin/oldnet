#include "simulator/node/storage.h"

#include <memory>

using namespace device;
using namespace protocol;

namespace simulator {

void FakeStorage::lose_unwritten()
{
	counts.checkpoints_lost += unwritten.size();
	unwritten.clear();
	unwritten_bytes = 0;
	reading.clear();
	dropping.clear();	// (the deletes it asked for go with it: its next process finds them written, and drops them again)
	for (int q : shards_unwritten)
		shards.erase(q);
	shards_unwritten.clear();
	for (int g : tables_unwritten)
		tables.erase(g);
	tables_unwritten.clear();
	m.storage_lost();
}

void FakeStorage::wipe()
{
	flash.clear();
	shards.clear();
	tables.clear();
}

// Written in its turn, or at once with no storage time; refused past the storage's cap (checkpoints_unwritten_max)
bool FakeStorage::checkpoint_put(const CheckpointId &k, std::vector<char> &&d)
{
	WorkMeter::Outside o(m.meter);
	const bool timed = env.config.device.storage.on();
	auto it = unwritten.find(k);
	const size_t others = unwritten_bytes - (it != unwritten.end() ? it->second.data.size() : 0);
	if (timed && others > 0 && others + d.size() > checkpoints_unwritten_max(env.set.requests_at_once, env.layout.store, env.model.checkpoint_most())) {
		counts.checkpoints_refused++;
		return false;
	}
	if (it != unwritten.end())	// put again: the one before is not written
		m.storage_cancel(it->second.write);
	const uint64_t no = ++puts;
	const size_t bytes = d.size();
	unwritten_bytes = others + bytes;
	Unwritten &u = unwritten[k] = Unwritten{ std::move(d), env.queue.now, no, 0 };
	u.write = m.storage_ask(device::StorageTier::write, [this, bytes] { return env.config.device.storage.ns(1, bytes); }, [this, k, no] {
		auto v = unwritten.find(k);
		if (v == unwritten.end() || v->second.id != no)	// dropped, or put again
			return;
		unwritten_bytes -= v->second.data.size();
		flash[k] = { std::move(v->second.data), v->second.t };
		unwritten.erase(v);
		m.protocol_call([this, k] { m.node->input(m.clock(), Stored::checkpoint_written(k)); });
	});
	return true;
}

bool FakeStorage::checkpoint_room(size_t incoming, size_t bytes) const
{
	WorkMeter::Outside o(m.meter);
	if (!env.config.device.storage.on())
		return true;
	const size_t before = unwritten_bytes + incoming;
	return before == 0 || before + bytes <= checkpoints_unwritten_max(env.set.requests_at_once, env.layout.store, env.model.checkpoint_most());
}

void FakeStorage::read_done(const CheckpointId &k, bool ok, std::vector<char> &&data)
{
	auto d = std::make_shared<std::vector<char>>(std::move(data));
	m.protocol_call([this, k, ok, d] { m.node->input(m.clock(), Stored::checkpoint_read(k, ok, std::move(*d))); });
}

// One in memory is read at once, off the node's loop; one written in its turn, a step's when the node starts from it
void FakeStorage::checkpoint_read(const CheckpointId &k, bool start)
{
	WorkMeter::Outside o(m.meter);
	const device::StorageTier tier = start ? device::StorageTier::step : device::StorageTier::others;
	if (auto u = unwritten.find(k); u != unwritten.end()) {
		auto data = std::make_shared<std::vector<char>>(u->second.data);
		m.later_for(0, [this, k, data] { read_done(k, true, std::move(*data)); });
		return;
	}
	if (auto r = reading.find(k); r != reading.end()) {
		m.storage_raise(r->second, tier);
		return;
	}
	reading[k] = m.storage_ask(tier, [this, k] {
		auto f = flash.find(k);		// as the storage has it now
		const uint64_t ns = env.config.device.storage.ns(1, f != flash.end() ? f->second.first.size() : 0);
		counts.read_back_ns += ns;
		return ns;
	}, [this, k] {
		reading.erase(k);
		auto f = flash.find(k);
		read_done(k, f != flash.end(), f != flash.end() ? std::vector<char>(f->second.first) : std::vector<char>());
	});
}

// gone from the process at once; from the storage once deleted, in its turn
void FakeStorage::checkpoint_drop(const CheckpointId &k)
{
	WorkMeter::Outside o(m.meter);
	if (auto u = unwritten.find(k); u != unwritten.end()) {
		unwritten_bytes -= u->second.data.size();
		m.storage_cancel(u->second.write);
		unwritten.erase(u);
	}
	if (flash.count(k)) {
		dropping.insert(k);
		m.storage_ask(device::StorageTier::write, [this] { return env.config.device.storage.ns(1, 0); }, [this, k] {
			flash.erase(k);
			dropping.erase(k);
		});
	}
}

// a step's rows of the tables, as many as T tokens' are, the same bytes on every node that holds them, a read a row
void FakeStorage::rows_read(uint32_t run_no, int g, int32_t step, int T, std::vector<int32_t> &&)
{
	WorkMeter::Outside o(m.meter);
	m.storage_ask(device::StorageTier::step, [this, T] { return env.config.device.storage.ns(env.config.model.rows_of(T), env.config.model.rows_bytes(T)); },
		      [this, run_no, g, step, T] {
			      auto d = std::make_shared<std::vector<char>>(env.config.model.rows_bytes(T), (char)(g * 7 + step));
			      m.protocol_call([this, run_no, g, step, d] { m.node->input(m.clock(), Stored::rows_read(run_no, g, step, true, std::move(*d))); });
		      });
}

// as the storage holds what the range is of when the read is done
void FakeStorage::range_read(const Name &range, uint64_t, size_t bytes)
{
	WorkMeter::Outside o(m.meter);
	m.storage_ask(device::StorageTier::others, [this, bytes] { return env.config.device.storage.ns(1, bytes); }, [this, range, bytes] {
		const bool ok = holds(range);
		auto d = std::make_shared<std::vector<char>>(ok ? bytes : 0, (char)(range.at * 31 + range.step + (int)range.kind));
		m.protocol_call([this, range, ok, d] { m.node->input(m.clock(), Stored::range_read(range, ok, std::move(*d))); });
	});
}

void FakeStorage::range_write(const Name &range, uint64_t, std::vector<char> &&data)
{
	WorkMeter::Outside o(m.meter);
	const size_t bytes = data.size();
	m.storage_ask(device::StorageTier::write, [this, bytes] { return env.config.device.storage.ns(1, bytes); }, [this, range] {
		if (range.kind == Kind::weights) {
			written_shard = range.at;
			written_at = env.queue.now;
		}
		m.protocol_call([this, range] { m.node->input(m.clock(), Stored::range_written(range)); });
	});
}

// held at once; past the process once its file is written
void FakeStorage::stored(const Name &whole)
{
	WorkMeter::Outside o(m.meter);
	const bool weights = whole.kind == Kind::weights;
	const int at = whole.at;
	(weights ? shards : tables).insert(at);
	(weights ? shards_unwritten : tables_unwritten).insert(at);
	m.storage_ask(device::StorageTier::write, [this] { return env.config.device.storage.ns(1, 0); },
		      [this, weights, at] { (weights ? shards_unwritten : tables_unwritten).erase(at); });
}

// the next start goes on from it once it is written
void FakeStorage::incarnation_put(uint32_t v)
{
	WorkMeter::Outside o(m.meter);
	counts.incarnations_learnt++;
	m.storage_ask(device::StorageTier::write, [this] { return env.config.device.storage.ns(1, 0); }, [this, v] { m.incarnation = v; });
}

}	// namespace simulator
