// A node's storage, like the real one (runtime/node/disk_storage.h): the weights of shards, the tables of stages, and
// the requests' logs, headers and marks; and snapshots. Ranges take their time to read and write, but their
// bytes are not kept.
// Every read and write is a job of the device's storage (SimulatedDevice::add_storage_job). For the process a change
// counts at once; only what was written outlives it.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "common/time.h"
#include "simulator/node/device.h"

namespace simulator {

// Objects of a storage: the weights of these shards and the tables of these stages.
struct StorageContents {
	std::set<int> shards, tables;

	bool empty() const { return shards.empty() && tables.empty(); }
};

struct FakeStorage : protocol::NodeStorage {
	std::set<int> shards, tables;                       // held, as the process sees it
	std::set<int> unwritten_weights, unwritten_tables;  // of these, not written yet
	// Of weights or tables; a snapshot is looked up in `snapshots`.
	bool holds(const protocol::ValueName &range) const
	{
		return (range.kind == protocol::ValueKind::weights ? shards : tables).contains(range.stage_or_shard);
	}
	StorageContents written_objects() const;  // what is left of them if the process goes now
	// A snapshot of a made-up KV cache. Its range 0 begins with the hash and the position count, and every byte
	// after them tells the snapshot and the range: a range that is missing, or of another snapshot, shows.
	struct FakeSnapshot {
		uint64_t bytes = 0;
		int32_t position_count = 0;
		uint64_t hash = 0;
		bool is_written = true;  // false: it is left out if the process goes now
	};
	std::map<protocol::ValueName, FakeSnapshot> snapshots;  // held whole, by range 0
	std::vector<char> make_snapshot_range(const protocol::ValueName &range, size_t bytes) const;
	// One being fetched: what its range 0 said, and each range written so far with the byte that fills it.
	struct ArrivingSnapshot {
		FakeSnapshot snapshot;
		std::map<int32_t, char> fillers;  // by range
	};
	std::map<protocol::ValueName, ArrivingSnapshot> arriving_snapshots;  // by range 0
	// The requests' logs. logs: written. unwritten_logs: being written. dropping_logs: dropped by the process, to
	// be deleted in the storage's turn.
	using Bytes = LogValuePool::Bytes;
	struct UnwrittenValue {
		Bytes bytes;
		uint64_t job_id = 0;
		Time put_at;
	};
	std::map<protocol::LogId, std::map<protocol::ValueName, Bytes>> logs, dropping_logs;
	std::map<protocol::LogId, std::map<protocol::ValueName, UnwrittenValue>> unwritten_logs;
	protocol::RequestMarks marks;   // the written ones
	uint64_t lost_log_version = 0;  // one more whenever logged values are lost or dropped
	// The bytes of the logs' values that it holds: those written, and those dropped that it has yet to delete.
	uint64_t log_bytes() const;
	// nullptr: none, or the process has dropped the log.
	Bytes written_value(const protocol::LogId &id, const protocol::ValueName &name) const;
	// A value that is still being written, too.
	Bytes any_value(const protocol::LogId &id, const protocol::ValueName &name) const;

	FakeStorage(SimulationEnvironment &env, SimulatedDevice &device)
		: env_(env),
		  device_(device)
	{
	}
	void drop_unwritten();  // the process goes, and with it all that it asked for
	void wipe();
	void lose_logs();  // broken on purpose: the process is not told
	// The `unread` fault: the next log value that is read fails, and from then on every value of the same step of
	// that log. A wipe ends it.
	void fail_next_log_read() { will_fail_next_log_read_ = true; }
	// For the report.
	struct Counts {
		// How often the process asked for that write; the longest that a logged value was only in memory.
		uint64_t written_incarnation_count = 0, max_log_unwritten_ns = 0;
		uint64_t range_read_ns = 0;      // the storage's time that the ranges read for others took
		uint64_t range_bytes_taken = 0;  // of the ranges taken from others, each once
		// The values put in its logs, each once: by the log's stage and, for a partial sum, its shard
		// (no_shard: any other value).
		std::map<std::pair<int, int>, uint64_t> values_logged = {};
	};
	Counts counts;

	void raise_incarnation(uint32_t incarnation) override;
	void read_range(
		const protocol::ValueName &range, uint64_t offset, size_t bytes, protocol::Priority priority) override;
	void write_range(const protocol::ValueName &range, uint64_t offset, std::vector<char> &&data, uint64_t pull,
		protocol::Priority priority) override;
	void record_object_stored(const protocol::ValueName &object) override;
	void read_table_rows(const protocol::ValueName &rows, int token_count, std::vector<int32_t> &&tokens,
		protocol::Priority priority) override;
	std::vector<protocol::StoredSnapshot> stored_snapshots() const override;
	void drop_object(const protocol::ValueName &object) override;
	void drop_written_ranges(const protocol::ValueName &object) override;
	void append_log(const protocol::LogId &id, const protocol::ValueName &name, Bytes bytes,
		protocol::Priority priority) override;
	void read_log(const protocol::LogId &id, const protocol::ValueName &name, protocol::Priority priority) override;
	void drop_log(const protocol::LogId &id) override;
	void write_mark(const protocol::RequestMark &mark) override;
	void wipe_and_restart() override;
	std::vector<protocol::StoredLog> stored_logs() const override;
	std::vector<protocol::RequestMark> stored_marks() const override { return marks.latest_marks(); }

private:
	SimulationEnvironment &env_;
	SimulatedDevice &device_;
	// One access of that many bytes. Returns the job's id.
	uint64_t add_access_job(protocol::Priority priority, uint64_t bytes, std::function<void()> done);
	void on_log_written(const protocol::LogId &id, const protocol::ValueName &name);
	// bytes: nullptr if the value could not be read.
	void give_log_value(const protocol::LogId &id, const protocol::ValueName &name, const Bytes &bytes);
	void give_range_written(const protocol::ValueName &range, uint64_t pull);
	void take_snapshot_range(const protocol::ValueName &range, const std::vector<char> &data);
	// The snapshot that the ranges written make. Nothing: one is missing, or is not of this snapshot.
	std::optional<FakeSnapshot> fetched_snapshot(
		const protocol::ValueName &object, const ArrivingSnapshot &arriving) const;

	std::map<std::pair<protocol::ValueName, uint64_t>, uint64_t> unwritten_ranges_;  // the job, by range and pull

	struct LogStep {
		protocol::LogId log;
		int32_t step = protocol::no_step;
		bool operator==(const LogStep &) const = default;
	};
	bool will_fail_next_log_read_ = false;  // the next value read sets unreadable_step_
	std::optional<LogStep> unreadable_step_;
	void pick_unreadable_step(const LogStep &read);
	bool is_unreadable(const LogStep &read) const { return unreadable_step_ == read; }
};

}  // namespace simulator
