#include "simulator/node/storage.h"

#include <format>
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
	logs_unwritten.clear();
	for (auto &[id, values] : logs_dropping)	// (as the checkpoints' deletes)
		logs[id].merge(values);
	logs_dropping.clear();
	m.storage_lost();
}

void FakeStorage::wipe()
{
	flash.clear();
	logs.clear();
	shards.clear();
	tables.clear();
	unreads = false;
	unread.reset();
}

void FakeStorage::forget_logs()
{
	logs.clear();
	logs_unwritten.clear();	// (their writes find them gone: dropped)
}

uint64_t FakeStorage::log_bytes() const
{
	uint64_t b = 0;
	for (const auto &[id, values] : logs)
		for (const auto &[n, bytes] : values)
			b += bytes->size();
	return b;
}

int32_t FakeStorage::log_steps_to(const RequestId &r) const
{
	int32_t to = NONE;
	for (auto it = logs.lower_bound(LogId{ r, -1 }); it != logs.end() && it->first.request == r; ++it)
		for (const auto &[n, bytes] : it->second)
			to = std::max(to, n.step);
	for (auto it = logs_unwritten.lower_bound(LogId{ r, -1 }); it != logs_unwritten.end() && it->first.request == r; ++it)
		for (const auto &[n, write] : it->second)
			to = std::max(to, n.step);
	return to;
}

// Written in its turn, or at once with no storage time; a name written or being written is not written again
void FakeStorage::log_put(const LogId &id, const Name &n, Bytes bytes)
{
	WorkMeter::Outside o(m.meter);
	if (const auto l = logs.find(id); l != logs.end() && l->second.count(n))
		return;
	if (const auto u = logs_unwritten.find(id); u != logs_unwritten.end() && u->second.count(n))
		return;
	const size_t size = bytes->size();
	LogWrite &w = logs_unwritten[id][n];
	w.bytes = std::move(bytes);
	w.write = m.storage_ask(device::StorageTier::write, [this, size] { return env.config.device.storage.ns(1, size); }, [this, id, n] {
		const auto u = logs_unwritten.find(id);
		if (u == logs_unwritten.end() || !u->second.count(n))	// dropped
			return;
		const auto v = u->second.find(n);
		logs[id][n] = std::move(v->second.bytes);
		u->second.erase(v);
		if (u->second.empty())
			logs_unwritten.erase(u);
		m.protocol_note([this, id, n] { m.node->input(m.clock(), Stored::log_written(id, n)); });	// (the node only notes it)
	});
}

void FakeStorage::log_read_done(const LogId &id, const Name &n, const Bytes &bytes)
{
	auto d = std::make_shared<std::vector<char>>(bytes ? *bytes : std::vector<char>());
	m.protocol_call([this, id, n, ok = bytes != nullptr, d] { m.node->input(m.clock(), Stored::log_read(id, n, ok, std::move(*d))); });
}

FakeStorage::Bytes FakeStorage::log_value(const LogId &id, const Name &n, bool unwritten) const
{
	if (const auto l = logs.find(id); l != logs.end())
		if (const auto v = l->second.find(n); v != l->second.end())
			return v->second;
	if (unwritten)
		if (const auto u = logs_unwritten.find(id); u != logs_unwritten.end())
			if (const auto v = u->second.find(n); v != u->second.end())
				return v->second.bytes;
	return nullptr;
}

// One not written yet is read at once, off the node's loop; one written in its turn
void FakeStorage::log_read(const LogId &id, const Name &n, bool step)
{
	WorkMeter::Outside o(m.meter);
	if (const auto u = logs_unwritten.find(id); u != logs_unwritten.end() && u->second.count(n)) {
		m.later_for(0, [this, id, n, b = log_value(id, n, true)] { log_read_done(id, n, b); });
		return;
	}
	m.storage_ask(step ? device::StorageTier::step : device::StorageTier::others, [this, id, n] {
		const Bytes b = log_value(id, n, false);	// as the storage has it now
		return env.config.device.storage.ns(1, b ? b->size() : 0);
	}, [this, id, n] {
		const Bytes b = log_value(id, n, false);
		log_read_done(id, n, b && reads_no_more(id, n) ? nullptr : b);
	});
}

// whether a value it holds, read now, is of the step read no more: the first read once the fault fell says which
bool FakeStorage::reads_no_more(const LogId &id, const Name &n)
{
	if (unreads) {
		unreads = false;
		unread.emplace(id, n.step);
		env.record.log(std::format("simulation: node {}'s storage reads step {} of request {}'s log of stage {} no more", m.id, n.step, id.request.str(), id.stage));
	}
	return unread && unread->first == id && unread->second == n.step;
}

// off the node's loop, as the storage's answers: by whoever holds the node's lives
void FakeStorage::restart_emptied()
{
	WorkMeter::Outside o(m.meter);
	m.later_for(0, [this] {
		if (m.restarts_emptied)
			m.restarts_emptied();
	});
}

// gone from the process at once; from the storage once deleted, in its turn
void FakeStorage::log_drop(const LogId &id)
{
	WorkMeter::Outside o(m.meter);
	if (const auto u = logs_unwritten.find(id); u != logs_unwritten.end()) {
		for (const auto &[n, w] : u->second)
			m.storage_cancel(w.write);
		logs_unwritten.erase(u);
	}
	if (const auto l = logs.find(id); l != logs.end()) {
		logs_dropping[id].merge(l->second);
		logs.erase(l);
		m.storage_ask(device::StorageTier::write, [this] { return env.config.device.storage.ns(1, 0); }, [this, id] { logs_dropping.erase(id); });
	}
}

std::vector<StoredLog> FakeStorage::logs_held() const
{
	std::vector<StoredLog> out;
	for (const auto &[id, values] : logs) {
		StoredLog &s = out.emplace_back(StoredLog{ id, {} });
		for (const auto &[n, bytes] : values)
			s.names.push_back(n);
	}
	return out;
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
