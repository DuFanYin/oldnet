#include "simulator/node/storage.h"

#include <algorithm>
#include <utility>

using namespace protocol;

namespace simulator {

namespace {

// The value of that name in that log. nullptr: none.
template <class Value>
const Value *find_value(const std::map<LogId, std::map<ValueName, Value>> &logs, const LogId &id, const ValueName &name)
{
	const auto log = logs.find(id);
	if (log == logs.end())
		return nullptr;
	const auto value = log->second.find(name);
	return value != log->second.end() ? &value->second : nullptr;
}

}  // namespace

// ---- what it holds

StoredObjects FakeStorage::written_objects() const
{
	StoredObjects written{ .shards = shards, .tables = tables };
	for (int shard : unwritten_weights)
		written.shards.erase(shard);
	for (int stage : unwritten_tables)
		written.tables.erase(stage);
	return written;
}

FakeStorage::Bytes FakeStorage::written_value(const LogId &id, const ValueName &name) const
{
	const Bytes *written = find_value(logs, id, name);
	return written ? *written : nullptr;
}

FakeStorage::Bytes FakeStorage::any_value(const LogId &id, const ValueName &name) const
{
	if (Bytes written = written_value(id, name))
		return written;
	const PendingLogWrite *unwritten = find_value(unwritten_logs, id, name);
	return unwritten ? unwritten->bytes : nullptr;
}

std::vector<StoredLog> FakeStorage::stored_logs() const
{
	std::vector<StoredLog> stored_logs;
	for (const auto &[id, values] : logs) {
		StoredLog &log = stored_logs.emplace_back(StoredLog{ .id = id, .names = {} });
		for (const auto &[name, bytes] : values)
			log.names.push_back(name);
	}
	return stored_logs;
}

void FakeStorage::drop_unwritten()
{
	StoredObjects written = written_objects();
	shards = std::move(written.shards);
	tables = std::move(written.tables);
	unwritten_weights.clear();
	unwritten_tables.clear();
	unwritten_logs.clear();
	lost_log_version++;
	// The deletes that the process asked for go with it. The next process finds these logs written and drops them
	// again.
	for (auto &[id, values] : dropping_logs)
		logs[id].merge(values);
	dropping_logs.clear();
	device_.drop_storage_requests();
}

void FakeStorage::wipe()
{
	logs.clear();
	marks = {};
	lost_log_version++;
	shards.clear();
	tables.clear();
	will_fail_next_log_read_ = false;
	unreadable_step_.reset();
}

void FakeStorage::lose_logs()
{
	logs.clear();
	// The writes under way will find nothing here and do nothing.
	unwritten_logs.clear();
	lost_log_version++;
}

uint64_t FakeStorage::request_access(StorageTier tier, uint64_t bytes, std::function<void()> done)
{
	return device_.request_storage(
		tier, [this, bytes] { return device_.spec.storage.duration_ns(1, bytes); }, std::move(done));
}

// ---- the requests' logs and marks

// A name that is written or being written is not written again.
void FakeStorage::append_log(const LogId &id, const ValueName &name, Bytes bytes)
{
	WorkMeter::OutsideSection outside(device_.meter);
	if (any_value(id, name))
		return;
	const size_t size = bytes->size();
	PendingLogWrite &put = unwritten_logs[id][name];
	put.bytes = env_.log_value_pool.share(id, name, std::move(bytes));
	put.put_at = env_.queue.now;
	put.request_id = request_access(StorageTier::log, size, [this, id, name] { on_log_written(id, name); });
}

// The write of a value has ended.
void FakeStorage::on_log_written(const LogId &id, const ValueName &name)
{
	const auto log = unwritten_logs.find(id);
	// The log was dropped meanwhile.
	if (log == unwritten_logs.end())
		return;
	const auto put = log->second.find(name);
	// The log was dropped meanwhile, and other values of it were put since.
	if (put == log->second.end())
		return;
	counts.max_log_unwritten_ns = std::max(counts.max_log_unwritten_ns, env_.queue.now - put->second.put_at);
	logs[id][name] = std::move(put->second.bytes);
	log->second.erase(put);
	if (log->second.empty())
		unwritten_logs.erase(log);
	// The node only notes this answer, which costs less than another.
	device_.give_noted_answer(
		[this, id, name] { device_.node->input(device_.local_time(), StorageAnswer::log_written(id, name)); });
}

// A value that is not written yet is read from memory: at once, but not inside this call. A written one is read in its
// turn.
void FakeStorage::read_log(const LogId &id, const ValueName &name, bool is_for_step)
{
	WorkMeter::OutsideSection outside(device_.meter);
	if (find_value(unwritten_logs, id, name)) {
		device_.call_after(
			0, [this, id, name, bytes = any_value(id, name)] { give_log_value(id, name, bytes); });
		return;
	}
	const auto read_ns = [this, id, name] {
		const Bytes bytes = written_value(id, name);  // as the storage has it when the read begins
		return device_.spec.storage.duration_ns(1, bytes ? bytes->size() : 0);
	};
	device_.request_storage(is_for_step ? StorageTier::step : StorageTier::others, read_ns, [this, id, name] {
		const Bytes bytes = written_value(id, name);
		const LogStep read{ .log = id, .step = name.step };
		if (bytes)
			pick_unreadable_step(read);
		give_log_value(id, name, is_unreadable(read) ? nullptr : bytes);
	});
}

void FakeStorage::give_log_value(const LogId &id, const ValueName &name, const Bytes &bytes)
{
	const bool is_read = bytes != nullptr;
	std::vector<char> data = is_read ? *bytes : std::vector<char>();
	device_.give_answer([this, id, name, is_read, data = std::move(data)]() mutable {
		device_.node->input(device_.local_time(), StorageAnswer::log_read(id, name, is_read, std::move(data)));
	});
}

// The first value read after the fault sets the step that can no longer be read. That read fails too.
void FakeStorage::pick_unreadable_step(const LogStep &read)
{
	if (!will_fail_next_log_read_)
		return;
	will_fail_next_log_read_ = false;
	unreadable_step_ = read;
	common::Line line("unreadable");
	line.put("node", device_.id)
		.put("requester", read.log.request.requester)
		.put("request", read.log.request.number);
	line.put("stage", read.log.stage).put("step", read.step);
	env_.record.write_event("run", line);
}

// For the process the log is gone at once. The storage deletes it in its turn.
void FakeStorage::drop_log(const LogId &id)
{
	WorkMeter::OutsideSection outside(device_.meter);
	lost_log_version++;
	if (const auto unwritten = unwritten_logs.find(id); unwritten != unwritten_logs.end()) {
		for (const auto &[name, put] : unwritten->second)
			device_.cancel_storage_request(put.request_id);
		unwritten_logs.erase(unwritten);
	}
	if (const auto written = logs.find(id); written != logs.end()) {
		dropping_logs[id].merge(written->second);
		logs.erase(written);
		request_access(StorageTier::log, 0, [this, id] {
			dropping_logs.erase(id);
			env_.log_value_pool.drop_unused(id);
		});
	}
}

// Adds a line to the file of the marks, or writes the file anew when that is due.
void FakeStorage::write_mark(const RequestMark &mark)
{
	WorkMeter::OutsideSection outside(device_.meter);
	const auto write_ns = [this, mark] {
		return device_.spec.storage.duration_ns(1, request_mark_bytes * marks.lines_to_write(mark));
	};
	device_.request_storage(StorageTier::log, write_ns, [this, mark] {
		marks.put(mark);
		device_.give_noted_answer(
			[this, mark] { device_.node->input(device_.local_time(), StorageAnswer::mark_written(mark)); });
	});
}

// ---- the weights and the tables

// The rows that a step's tokens need, one read per row. Every node that holds the tables gives the same bytes.
void FakeStorage::read_table_rows(const ValueName &rows, int token_count, std::vector<int32_t> &&)
{
	WorkMeter::OutsideSection outside(device_.meter);
	const FakeModel &model = env_.config.model;
	const uint64_t row_count = model.row_count(token_count), bytes = model.rows_bytes(token_count);
	const auto read_ns = [this, row_count, bytes] { return device_.spec.storage.duration_ns(row_count, bytes); };
	device_.request_storage(StorageTier::step, read_ns, [this, rows, bytes] {
		std::vector<char> data(bytes, (char)(rows.stage_or_shard * 7 + rows.step));
		device_.give_answer([this, rows, data = std::move(data)]() mutable {
			device_.node->input(
				device_.local_time(), StorageAnswer::rows_read(rows, true, std::move(data)));
		});
	});
}

// The range counts as held if the storage holds its object when the read ends.
void FakeStorage::read_range(const ValueName &range, uint64_t, size_t bytes)
{
	WorkMeter::OutsideSection outside(device_.meter);
	request_access(StorageTier::others, bytes, [this, range, bytes] {
		const bool is_held = holds(range);
		std::vector<char> data(
			is_held ? bytes : 0, (char)(range.stage_or_shard * 31 + range.step + (int)range.kind));
		device_.give_answer([this, range, is_held, data = std::move(data)]() mutable {
			device_.node->input(
				device_.local_time(), StorageAnswer::range_read(range, is_held, std::move(data)));
		});
	});
}

void FakeStorage::write_range(const ValueName &range, uint64_t, std::vector<char> &&data)
{
	WorkMeter::OutsideSection outside(device_.meter);
	request_access(StorageTier::write, data.size(), [this, range] {
		device_.give_answer([this, range] {
			device_.node->input(device_.local_time(), StorageAnswer::range_written(range));
		});
	});
}

// For the process the object is held at once. It outlives the process only once this write has ended.
void FakeStorage::mark_object_stored(const ValueName &object)
{
	WorkMeter::OutsideSection outside(device_.meter);
	const bool is_shard = object.kind == ValueKind::weights;
	std::set<int> &stored = is_shard ? shards : tables;
	std::set<int> &unwritten = is_shard ? unwritten_weights : unwritten_tables;
	stored.insert(object.stage_or_shard);
	unwritten.insert(object.stage_or_shard);
	request_access(StorageTier::write, 0,
		[&unwritten, stage_or_shard = object.stage_or_shard] { unwritten.erase(stage_or_shard); });
}

// ---- the node's process

// The next start counts on from this incarnation, once it is written.
void FakeStorage::raise_incarnation(uint32_t incarnation)
{
	WorkMeter::OutsideSection outside(device_.meter);
	counts.written_incarnation_count++;
	request_access(StorageTier::write, 0, [this, incarnation] { device_.incarnation = incarnation; });
}

// Not inside this call: like the storage's answers, it comes later. The cluster restarts the node.
void FakeStorage::wipe_and_restart()
{
	WorkMeter::OutsideSection outside(device_.meter);
	device_.call_after(0, [this] {
		if (device_.on_wipe_and_restart)
			device_.on_wipe_and_restart();
	});
}

}  // namespace simulator
