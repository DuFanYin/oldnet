#include "simulator/node/storage.h"

#include <format>
#include <memory>

using namespace device;
using namespace protocol;

namespace simulator {

void FakeStorage::lose_unwritten()
{
	for (int q : shards_unwritten)
		shards.erase(q);
	shards_unwritten.clear();
	for (int g : tables_unwritten)
		tables.erase(g);
	tables_unwritten.clear();
	logs_unwritten.clear();
	logs_lost++;
	for (auto &[id, values] : logs_dropping)	// (the deletes it asked for go with it: its next process finds them written, and drops them again)
		logs[id].merge(values);
	logs_dropping.clear();
	m.storage_lost();
}

void FakeStorage::wipe()
{
	logs.clear();
	marks = {};
	logs_lost++;
	shards.clear();
	tables.clear();
	unreads = false;
	unread.reset();
}

void FakeStorage::forget_logs()
{
	logs.clear();
	logs_unwritten.clear();	// (their writes find them gone: dropped)
	logs_lost++;
}

uint64_t FakeStorage::log_bytes() const
{
	uint64_t b = 0;
	for (const auto &[id, values] : logs)
		for (const auto &[n, bytes] : values)
			b += bytes->size();
	return b;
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
	w.bytes = env.logged.one(id, n, std::move(bytes));
	w.t = env.queue.now;
	w.write = m.storage_ask(device::StorageTier::log, [this, size] { return m.dev.storage.ns(1, size); }, [this, id, n] {
		const auto u = logs_unwritten.find(id);
		if (u == logs_unwritten.end() || !u->second.count(n))	// dropped
			return;
		const auto v = u->second.find(n);
		counts.log_unwritten_most_ns = std::max(counts.log_unwritten_most_ns, env.queue.now - v->second.t);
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
		return m.dev.storage.ns(1, b ? b->size() : 0);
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
		env.record.event("run", device::Line("unreadable").put("node", m.id).put("requester", id.request.requester).put("request", id.request.number).put("stage", id.stage).put("step", n.step));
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
	logs_lost++;
	if (const auto u = logs_unwritten.find(id); u != logs_unwritten.end()) {
		for (const auto &[n, w] : u->second)
			m.storage_cancel(w.write);
		logs_unwritten.erase(u);
	}
	if (const auto l = logs.find(id); l != logs.end()) {
		logs_dropping[id].merge(l->second);
		logs.erase(l);
		m.storage_ask(device::StorageTier::log, [this] { return m.dev.storage.ns(1, 0); }, [this, id] {
			logs_dropping.erase(id);
			env.logged.dropped(id);
		});
	}
}

// a line of the marks' file, or the file again
void FakeStorage::mark_put(const RequestMark &mark)
{
	WorkMeter::Outside o(m.meter);
	m.storage_ask(device::StorageTier::log, [this, mark] { return m.dev.storage.ns(1, request_mark_bytes * marks.next_lines(mark)); }, [this, mark] {
		marks.put(mark);
		m.protocol_note([this, mark] { m.node->input(m.clock(), Stored::mark_written(mark)); });
	});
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

// a step's rows of the tables, as many as T tokens' are, the same bytes on every node that holds them, a read a row
void FakeStorage::rows_read(uint32_t run_no, int g, int32_t step, int T, std::vector<int32_t> &&)
{
	WorkMeter::Outside o(m.meter);
	m.storage_ask(device::StorageTier::step, [this, T] { return m.dev.storage.ns(env.config.model.rows_of(T), env.config.model.rows_bytes(T)); },
		      [this, run_no, g, step, T] {
			      const bool ok = !no_rows;
			      auto d = std::make_shared<std::vector<char>>(ok ? env.config.model.rows_bytes(T) : 0, (char)(g * 7 + step));
			      counts.rows_failed += !ok;
			      m.protocol_call([this, run_no, g, step, ok, d] { m.node->input(m.clock(), Stored::rows_read(run_no, g, step, ok, std::move(*d))); });
		      });
}

// as the storage holds what the range is of when the read is done
void FakeStorage::range_read(const Name &range, uint64_t, size_t bytes)
{
	WorkMeter::Outside o(m.meter);
	m.storage_ask(device::StorageTier::others, [this, bytes] { return m.dev.storage.ns(1, bytes); }, [this, range, bytes] {
		const bool ok = holds(range);
		auto d = std::make_shared<std::vector<char>>(ok ? bytes : 0, (char)(range.at * 31 + range.step + (int)range.kind));
		m.protocol_call([this, range, ok, d] { m.node->input(m.clock(), Stored::range_read(range, ok, std::move(*d))); });
	});
}

void FakeStorage::range_write(const Name &range, uint64_t, std::vector<char> &&data)
{
	WorkMeter::Outside o(m.meter);
	const size_t bytes = data.size();
	m.storage_ask(device::StorageTier::write, [this, bytes] { return m.dev.storage.ns(1, bytes); }, [this, range] {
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
	m.storage_ask(device::StorageTier::write, [this] { return m.dev.storage.ns(1, 0); },
		      [this, weights, at] { (weights ? shards_unwritten : tables_unwritten).erase(at); });
}

// the next start goes on from it once it is written
void FakeStorage::incarnation_put(uint32_t v)
{
	WorkMeter::Outside o(m.meter);
	counts.incarnations_learnt++;
	m.storage_ask(device::StorageTier::write, [this] { return m.dev.storage.ns(1, 0); }, [this, v] { m.incarnation = v; });
}

}	// namespace simulator
