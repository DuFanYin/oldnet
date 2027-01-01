#include "simulator/node/storage.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <optional>
#include <utility>

#include "common/find_in.h"
#include "common/numbers.h"
#include "common/time.h"

using namespace protocol;

namespace simulator {

namespace {

// nullptr: none.
template <class Value>
const Value *find_value(const std::map<LogId, std::map<ValueName, Value>> &logs, const LogId &id, const ValueName &name)
{
	const auto *log = common::find_in(logs, id);
	return log ? common::find_in(*log, name) : nullptr;
}

}  // namespace

// ---- what it holds

StorageContents FakeStorage::written_objects() const
{
	StorageContents written{ .shards = shards, .tables = tables };
	for (int shard : unwritten_weights)
		written.shards.erase(shard);
	for (int stage : unwritten_tables)
		written.tables.erase(stage);
	return written;
}

uint64_t FakeStorage::log_bytes() const
{
	uint64_t bytes = 0;
	for (const auto *held : { &logs, &dropping_logs })
		for (const auto &[id, values] : *held)
			for (const auto &[name, value] : values)
				bytes += value->size();
	return bytes;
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
	const UnwrittenValue *unwritten = find_value(unwritten_logs, id, name);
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
	StorageContents written = written_objects();
	shards = std::move(written.shards);
	tables = std::move(written.tables);
	unwritten_weights.clear();
	unwritten_tables.clear();
	unwritten_logs.clear();
	std::erase_if(snapshots, [](const auto &snapshot) { return !snapshot.second.is_written; });
	arriving_snapshots.clear();
	unwritten_ranges_.clear();
	lost_log_version++;
	// The deletes that the process asked for go with it: the next process finds these logs.
	for (auto &[id, values] : dropping_logs)
		logs[id].merge(values);
	dropping_logs.clear();
	device_.drop_storage_jobs();
}

void FakeStorage::wipe()
{
	logs.clear();
	marks = {};
	lost_log_version++;
	shards.clear();
	tables.clear();
	snapshots.clear();
	arriving_snapshots.clear();
	will_fail_next_log_read_ = false;
	unreadable_step_.reset();
}

void FakeStorage::lose_logs()
{
	logs.clear();
	// The writes under way find nothing here and do nothing.
	unwritten_logs.clear();
	lost_log_version++;
}

uint64_t FakeStorage::add_access_job(Priority priority, uint64_t bytes, std::function<void()> done)
{
	return device_.add_storage_job(
		priority, [this, bytes] { return device_.spec.storage.duration_ns(1, bytes); }, std::move(done));
}

// ---- the requests' logs and marks

void FakeStorage::append_log(const LogId &id, const ValueName &name, Bytes bytes, Priority priority)
{
	WorkMeter::OutsideSection outside(device_.meter);
	if (any_value(id, name)) {
		env_.record.record_failed_check(
			device_.name(), std::format("{} appended to its log again", name.str()));
		return;
	}
	const int of_shard = name.kind == ValueKind::partial_sum ? name.shard() : no_shard;
	counts.values_logged[{ id.stage, of_shard }]++;
	const size_t size = bytes->size();
	UnwrittenValue &put = unwritten_logs[id][name];
	put.bytes = env_.log_value_pool.share(id, name, std::move(bytes));
	put.put_at = env_.queue.now;
	put.job_id = add_access_job(priority, size, [this, id, name] { on_log_written(id, name); });
}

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
	counts.max_log_unwritten_ns = std::max(counts.max_log_unwritten_ns, (env_.queue.now - put->second.put_at).ns());
	logs[id][name] = std::move(put->second.bytes);
	log->second.erase(put);
	if (log->second.empty())
		unwritten_logs.erase(log);
	device_.give_noted_answer(
		[this, id, name] { device_.node->input(device_.local_time(), LogWritten(id, name)); });
}

// A value that is not written yet is read from memory.
void FakeStorage::read_log(const LogId &id, const ValueName &name, Priority priority)
{
	WorkMeter::OutsideSection outside(device_.meter);
	if (find_value(unwritten_logs, id, name)) {
		device_.call_after(
			Duration{}, [this, id, name, bytes = any_value(id, name)] { give_log_value(id, name, bytes); });
		return;
	}
	const auto read_ns = [this, id, name] {
		const Bytes bytes = written_value(id, name);
		return device_.spec.storage.duration_ns(1, bytes ? bytes->size() : 0);
	};
	device_.add_storage_job(priority, read_ns, [this, id, name] {
		const Bytes bytes = written_value(id, name);
		const LogStep read{ .log = id, .step = name.step };
		if (bytes)
			pick_unreadable_step(read);
		give_log_value(id, name, is_unreadable(read) ? nullptr : bytes);
	}, storage_step(priority, name));
}

void FakeStorage::give_log_value(const LogId &id, const ValueName &name, const Bytes &bytes)
{
	const bool is_read = bytes != nullptr;
	std::vector<char> data = is_read ? *bytes : std::vector<char>();
	device_.give_answer([this, id, name, is_read, data = std::move(data)]() mutable {
		device_.node->input(device_.local_time(), LogRead(id, name, is_read, std::move(data)));
	});
}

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

void FakeStorage::drop_log(const LogId &id)
{
	WorkMeter::OutsideSection outside(device_.meter);
	lost_log_version++;
	if (const auto unwritten = unwritten_logs.find(id); unwritten != unwritten_logs.end()) {
		for (const auto &[name, put] : unwritten->second)
			device_.cancel_storage_job(put.job_id);
		unwritten_logs.erase(unwritten);
	}
	if (const auto written = logs.find(id); written != logs.end()) {
		dropping_logs[id].merge(written->second);
		logs.erase(written);
		add_access_job(log_write_priority, 0, [this, id] {
			dropping_logs.erase(id);
			env_.log_value_pool.drop_unused(id);
		});
	}
}

// Takes the time of one more line in the file of the marks, or of the whole file when it is written anew.
void FakeStorage::write_mark(const RequestMark &mark)
{
	WorkMeter::OutsideSection outside(device_.meter);
	const auto write_ns = [this, mark] {
		return device_.spec.storage.duration_ns(1, request_mark_bytes * marks.lines_to_write(mark));
	};
	device_.add_storage_job(log_write_priority, write_ns, [this, mark] {
		marks.put(mark);
		device_.give_noted_answer(
			[this, mark] { device_.node->input(device_.local_time(), MarkWritten(mark)); });
	});
}

// ---- the weights and the tables

// One read per row. Every node that holds the tables gives the same bytes.
void FakeStorage::read_table_rows(const ValueName &rows, int token_count, std::vector<int32_t> &&, Priority priority)
{
	WorkMeter::OutsideSection outside(device_.meter);
	const FakeModel &model = env_.config.model;
	const uint64_t row_count = model.row_count(token_count), bytes = model.rows_bytes(token_count);
	const auto read_ns = [this, row_count, bytes] { return device_.spec.storage.duration_ns(row_count, bytes); };
	device_.add_storage_job(priority, read_ns, [this, rows, bytes] {
		std::vector<char> data(bytes, static_cast<char>(rows.stage_or_shard * 7 + rows.step));
		device_.give_answer([this, rows, data = std::move(data)]() mutable {
			device_.node->input(device_.local_time(), RowsRead(rows, true, std::move(data)));
		});
	}, storage_step(priority, rows));
}

void FakeStorage::read_range(const ValueName &range, uint64_t, size_t bytes, Priority priority)
{
	WorkMeter::OutsideSection outside(device_.meter);
	add_access_job(priority, bytes, [this, range, bytes] {
		counts.range_read_ns += device_.spec.storage.duration_ns(1, bytes);
		const bool is_held = is_snapshot(range) ? snapshots.contains(stored_object_name(range)) : holds(range);
		std::vector<char> data = is_held && is_snapshot(range)
			? make_snapshot_range(range, bytes)
			: std::vector<char>(is_held ? bytes : 0,
				  static_cast<char>(
					  range.stage_or_shard * 31 + range.step + std::to_underlying(range.kind)));
		device_.give_answer([this, range, is_held, data = std::move(data)]() mutable {
			device_.node->input(device_.local_time(), RangeRead(range, is_held, std::move(data)));
		});
	});
}

// A range whose pull was given up meanwhile was answered then (drop_written_ranges).
void FakeStorage::write_range(
	const ValueName &range, uint64_t, std::vector<char> &&data, uint64_t pull, Priority priority)
{
	WorkMeter::OutsideSection outside(device_.meter);
	counts.range_bytes_taken += data.size();
	if (is_snapshot(range))
		take_snapshot_range(range, data);
	unwritten_ranges_[{ range, pull }] = add_access_job(priority, data.size(), [this, range, pull] {
		if (unwritten_ranges_.erase({ range, pull }) > 0)
			give_range_written(range, pull);
	});
}

void FakeStorage::give_range_written(const ValueName &range, uint64_t pull)
{
	device_.give_answer(
		[this, range, pull] { device_.node->input(device_.local_time(), RangeWritten(range, pull)); });
}

// ---- the snapshots

static char snapshot_filler(uint64_t hash, int32_t range)
{
	return static_cast<char>((hash >> 8 * (range % 8)) + common::narrow<uint64_t>(range));
}

std::vector<char> FakeStorage::make_snapshot_range(const ValueName &range, size_t bytes) const
{
	const FakeSnapshot &snapshot = snapshots.at(stored_object_name(range));
	std::vector<char> data(bytes, snapshot_filler(snapshot.hash, range.range()));
	if (range.range() == 0 && bytes >= sizeof snapshot.hash + sizeof snapshot.position_count) {
		memcpy(data.data(), &snapshot.hash, sizeof snapshot.hash);
		memcpy(data.data() + sizeof snapshot.hash, &snapshot.position_count, sizeof snapshot.position_count);
	}
	return data;
}

void FakeStorage::take_snapshot_range(const ValueName &range, const std::vector<char> &data)
{
	ArrivingSnapshot &arriving = arriving_snapshots[stored_object_name(range)];
	FakeSnapshot &snapshot = arriving.snapshot;
	if (range.range() == 0 && data.size() >= sizeof snapshot.hash + sizeof snapshot.position_count) {
		memcpy(&snapshot.hash, data.data(), sizeof snapshot.hash);
		memcpy(&snapshot.position_count, data.data() + sizeof snapshot.hash, sizeof snapshot.position_count);
	}
	if (!data.empty())
		arriving.fillers[range.range()] = data.back();
}

std::optional<FakeStorage::FakeSnapshot> FakeStorage::fetched_snapshot(
	const ValueName &object, const ArrivingSnapshot &arriving) const
{
	if (!arriving.fillers.contains(0))
		return std::nullopt;
	FakeSnapshot fetched = arriving.snapshot;
	fetched.bytes = env_.graph.snapshot_bytes(object.shard(), fetched.position_count);
	const int32_t range_count = env_.graph.config().count_ranges(fetched.bytes);
	for (int32_t range = 0; range < range_count; range++) {
		const auto filler = arriving.fillers.find(range);
		if (filler == arriving.fillers.end() || filler->second != snapshot_filler(fetched.hash, range))
			return std::nullopt;
	}
	return fetched;
}

std::vector<StoredSnapshot> FakeStorage::stored_snapshots() const
{
	std::vector<StoredSnapshot> stored;
	for (const auto &[name, snapshot] : snapshots)
		if (snapshot.is_written)
			stored.push_back(StoredSnapshot{ .snapshot = name, .bytes = snapshot.bytes });
	return stored;
}

void FakeStorage::drop_object(const ValueName &object)
{
	WorkMeter::OutsideSection outside(device_.meter);
	snapshots.erase(object);
}

// Of weights and tables no range is kept (write_range).
void FakeStorage::drop_written_ranges(const ValueName &object)
{
	WorkMeter::OutsideSection outside(device_.meter);
	arriving_snapshots.erase(object);
	std::erase_if(unwritten_ranges_, [&](const auto &entry) {
		const auto &[range, pull] = entry.first;
		if (stored_object_name(range) != object)
			return false;
		device_.cancel_storage_job(entry.second);
		device_.call_after(Duration{}, [this, range, pull] { give_range_written(range, pull); });
		return true;
	});
}

void FakeStorage::record_object_stored(const ValueName &object)
{
	WorkMeter::OutsideSection outside(device_.meter);
	if (is_snapshot(object)) {
		const auto arriving = arriving_snapshots.extract(object);
		std::optional<FakeSnapshot> fetched =
			arriving ? fetched_snapshot(object, arriving.mapped()) : std::nullopt;
		if (!fetched) {
			env_.record.record_failed_check(device_.name(),
				std::format("the snapshot {} said to be whole without every range of it written",
					object.str()));
			return;
		}
		fetched->is_written = false;
		snapshots.try_emplace(object, *fetched);  // one that the compute side saved meanwhile is the same
		add_access_job(Priority::background, 0, [this, object] {
			if (const auto held = snapshots.find(object); held != snapshots.end())
				held->second.is_written = true;
		});
		return;
	}
	const bool is_shard = object.kind == ValueKind::weights;
	std::set<int> &stored = is_shard ? shards : tables;
	std::set<int> &unwritten = is_shard ? unwritten_weights : unwritten_tables;
	stored.insert(object.stage_or_shard);
	unwritten.insert(object.stage_or_shard);
	add_access_job(Priority::background, 0,
		[&unwritten, stage_or_shard = object.stage_or_shard] { unwritten.erase(stage_or_shard); });
}

// ---- the node's process

void FakeStorage::raise_incarnation(uint32_t incarnation)
{
	WorkMeter::OutsideSection outside(device_.meter);
	counts.written_incarnation_count++;
	add_access_job(Priority::extra_copy, 0, [this, incarnation] { device_.incarnation = incarnation; });
}

void FakeStorage::wipe_and_restart()
{
	WorkMeter::OutsideSection outside(device_.meter);
	device_.call_after(Duration{}, [this] {
		if (device_.on_wipe_and_restart)
			device_.on_wipe_and_restart();
	});
}

}  // namespace simulator
