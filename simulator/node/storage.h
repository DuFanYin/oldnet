// A node's storage, like the real one (runtime/node/disk_storage.h). It holds the weights of shards, the tables of
// stages, and the requests' logs, headers and marks. The ranges of weights and tables take their time to read and
// write, but their bytes are not kept: the made-up model has none.
// Every read and write is a request in the queue of the device's storage (SimulatedDevice::request_storage), with the
// tier of whoever waits for it. For the process a change counts at once; a logged value that is not written yet is read
// from memory. What outlives the process is what was written. A restart keeps that; a wipe leaves nothing, and the node
// pulls its weights and tables again.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "simulator/node/device.h"

namespace simulator {

// The shards whose weights, and the stages whose tables, a storage holds.
struct StoredObjects {
	std::set<int> shards, tables;
};

struct FakeStorage : protocol::NodeStorage {
	std::set<int> shards, tables;                       // held, as the process sees it
	std::set<int> unwritten_weights, unwritten_tables;  // of these, not written yet: the shards; the stages
	bool holds(const protocol::ValueName &range) const
	{
		return (range.kind == protocol::ValueKind::weights ? shards : tables).contains(range.stage_or_shard);
	}
	StoredObjects written_objects() const;  // what is left of them if the process goes now
	// The storage report of node `id`: where this storage differs from the layout.
	protocol::StorageDiff storage_diff(const protocol::Layout &layout, int id) const
	{
		return layout.make_storage_diff(id, shards, tables);
	}
	// The values of the requests' logs, by name. logs: written. unwritten_logs: being written, each with its
	// request to the storage. dropping_logs: dropped by the process, to be deleted in the storage's turn. The bytes
	// are shared with the node while it holds them, and with the other storages (SharedLogValues).
	using Bytes = SharedLogValues::Bytes;
	struct PendingLogWrite {
		Bytes bytes;
		uint64_t request_id = 0, put_at = 0;  // put_at: when it was put
	};
	std::map<protocol::LogId, std::map<protocol::ValueName, Bytes>> logs, dropping_logs;
	std::map<protocol::LogId, std::map<protocol::ValueName, PendingLogWrite>> unwritten_logs;
	protocol::RequestMarks marks;  // the written ones
	// One more whenever logged values are lost or dropped; the oracle reads it.
	uint64_t lost_log_version = 0;
	// A written value of a log. nullptr: none, or the process has dropped the log.
	Bytes written_value(const protocol::LogId &id, const protocol::ValueName &name) const;
	// The same, or a value that is still being written.
	Bytes any_value(const protocol::LogId &id, const protocol::ValueName &name) const;

	FakeStorage(SimulationEnvironment &env, SimulatedDevice &device)
		: env_(env),
		  device_(device)
	{
	}
	void drop_unwritten();  // the process goes: what was not written is lost, and so is what it asked for
	void wipe();            // empties it: the logs, the marks, the weights and the tables
	// Broken on purpose: all logs are lost, written or not, and the process is not told.
	void lose_logs();
	// The `unread` fault. The next log value that is read fails, and from then on every value of the same step of
	// that log. The bytes stay. A wipe ends it.
	void fail_next_read() { will_fail_next_read_ = true; }
	// For the report: how often an incarnation was written, and the longest time that a logged value was only in
	// memory.
	struct Counts {
		uint64_t written_incarnation_count = 0, max_log_unwritten_ns = 0;
	};
	Counts counts;

	void raise_incarnation(uint32_t incarnation) override;
	void read_range(const protocol::ValueName &range, uint64_t offset, size_t bytes) override;
	void write_range(const protocol::ValueName &range, uint64_t offset, std::vector<char> &&data) override;
	void mark_object_stored(const protocol::ValueName &object) override;
	void read_table_rows(
		uint32_t run_number, int stage, int32_t step, int token_count, std::vector<int32_t> &&tokens) override;
	void append_log(const protocol::LogId &id, const protocol::ValueName &name, Bytes bytes) override;
	void read_log(const protocol::LogId &id, const protocol::ValueName &name, bool is_for_step) override;
	void drop_log(const protocol::LogId &id) override;
	void write_mark(const protocol::RequestMark &mark) override;
	void wipe_and_restart() override;
	std::vector<protocol::StoredLog> stored_logs() const override;
	std::vector<protocol::RequestMark> stored_marks() const override { return marks.latest_marks(); }

private:
	SimulationEnvironment &env_;
	SimulatedDevice &device_;
	// Asks for one access of that many bytes, in its turn. `done` is called once it has ended. Returns the request.
	uint64_t ask(protocol::StorageTier tier, uint64_t bytes, std::function<void()> done);
	void on_log_written(const protocol::LogId &id, const protocol::ValueName &name);
	// A `bytes` of nullptr says that the value could not be read.
	void give_log_value(const protocol::LogId &id, const protocol::ValueName &name, const Bytes &bytes);

	struct LogStep {
		protocol::LogId log;
		int32_t step = protocol::no_step;
		bool operator==(const LogStep &) const = default;
	};
	bool will_fail_next_read_ = false;        // the next value read sets unreadable_step_
	std::optional<LogStep> unreadable_step_;  // the step that can no longer be read
	void settle_unreadable(const LogStep &read);
	bool is_unreadable(const LogStep &read) const { return unreadable_step_ == read; }
};

}  // namespace simulator
