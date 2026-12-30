// A node's storage, which outlives its process: the directory n<id>/ in the plan's dir. Its files:
//   incarnation     1 at the node's first start, and one more at each start after it
//   stores, tables  the shards, and the stages' tables, that the storage holds
//   logs/<requester>_<number>_<stage>
//                   a request's log at a stage (LogId; the request's headers are the log of stage -1). Its values are
//                   one after another, each a header and its bytes. The header is little-endian: how many bytes, 4; the
//                   name's kind, 1, its all-reduce, 1, its slice, 2, its stage or shard, 4, its step, 4; the bytes'
//                   digest, 8
//   requests        the requests' marks (RequestMark), 20 bytes each, little-endian: the requester, the number, the
//                   first token's step, how many tokens to generate, and the digest of these, 4 each
//   snapshots/<requester>_<number>_<shard>_<step>
//                   a snapshot of a KV cache: the saved state's length, 8, little-endian; the state; zeros up to the
//                   snapshot's size. Until it is whole and synced it is <name>.saving (saved) or <name>.part (fetched)
//   emptied         a mark: whoever finds it as it starts wipes the storage first
//
// What a kill cut short, at the end of a log or of the marks, is cut off as the process starts.
//
// The model's file stands for the bytes of the weights and of the tables. So the ranges read and written here take the
// storage's time, and what is written of them is not kept. A snapshot's ranges are its own bytes.
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "common/file_descriptor.h"
#include "model/tables.h"
#include "planning/stage.h"
#include "protocol/base/bytes.h"
#include "protocol/io/request_marks.h"
#include "protocol/io/storage.h"
#include "runtime/node/storage_thread.h"

namespace runtime {

// Each read and each write is a job to the storage's thread, of the priority of what waits for it, so the loop never
// waits for the storage. A write that fails is as bad as a value that cannot be read: the storage is wiped, and the
// process restarts.
class DiskStorage final : public protocol::NodeStorage {
public:
	// What the storage calls, given before anything is asked of it.
	struct Hooks {
		// An answer to the protocol (NodeStorage). It is called on the storage's thread, or on the caller's for
		// a log's value that is not written yet, so it may not call the protocol at once. Two writes of one
		// kind are told of in the order they were asked. A value whose log was dropped before it was written is
		// not told of.
		std::function<void(protocol::StorageAnswer &&answer)> answer = [](protocol::StorageAnswer &&) {};
		// Reads the rows of a stage's tables from the model's files (ShardSlot::read_rows). Nothing: it could
		// not. It is called on the storage's thread.
		std::function<std::optional<model::StoredRows>(
			int stage, int token_count, const std::vector<int32_t> &tokens)>
			read_rows = [](auto &&...) { return std::nullopt; };
		// Starts the process again (wipe_and_restart). It does not return.
		std::function<void()> restart = [] {};
	};

	// assigned_shards, assigned_tables: what the layout has the node store. The first start takes them. From then
	// on the storage's own files say what it holds.
	DiskStorage(const std::string &run_dir, int id, const std::set<int> &assigned_shards,
		const std::set<int> &assigned_tables, StorageThread &storage_thread);
	~DiskStorage() override;  // what is still to be written is written first
	void start(Hooks hooks);

	uint32_t incarnation() const { return incarnation_; }
	// What the storage holds, asked from any thread.
	std::set<int> shards() const;
	std::set<int> tables() const;
	bool holds(int shard) const;
	bool holds_tables(int tables_stage) const;

	std::vector<protocol::StoredLog> stored_logs() const override { return found_logs_; }
	std::vector<protocol::RequestMark> stored_marks() const override { return found_marks_; }
	void raise_incarnation(uint32_t incarnation) override;
	void read_range(
		const protocol::ValueName &range, uint64_t offset, size_t bytes, protocol::Priority priority) override;
	void write_range(const protocol::ValueName &range, uint64_t offset, std::vector<char> &&data, uint64_t pull,
		protocol::Priority priority) override;
	void record_object_stored(const protocol::ValueName &object) override;
	void read_table_rows(const protocol::ValueName &rows, int token_count, std::vector<int32_t> &&tokens,
		protocol::Priority priority) override;
	std::vector<protocol::StoredSnapshot> stored_snapshots() const override { return found_snapshots_; }
	void drop_object(const protocol::ValueName &object) override;
	void drop_written_ranges(const protocol::ValueName &object) override;
	void append_log(const protocol::LogId &log, const protocol::ValueName &name, protocol::SharedBytes bytes,
		protocol::Priority priority) override;
	void read_log(
		const protocol::LogId &log, const protocol::ValueName &name, protocol::Priority priority) override;
	void drop_log(const protocol::LogId &log) override;
	void write_mark(const protocol::RequestMark &mark) override;
	// From any thread. The storage is marked to be wiped, and the process restarts. The next process wipes
	// it before it reads anything, however this one ends: so no thread is left that could write into it. From here
	// on nothing more is written, and nothing is told.
	void wipe_and_restart() override;

	// The bytes of the logs' values that it holds: those written whose log's file is not deleted yet.
	uint64_t log_bytes() const;

	// ---- for the compute side: a snapshot by the state that a KV cache saves

	static bool fits_snapshot(uint64_t state_bytes, uint64_t bytes)
	{
		return bytes >= sizeof(planning::SavedStateLength) &&
			state_bytes <= bytes - sizeof(planning::SavedStateLength);
	}
	// Writes the snapshot, of `bytes` in all, and calls `done` on the storage's thread once it is held whole.
	// Called on any thread. `done` is not called if the write fails.
	void write_snapshot(const protocol::ValueName &snapshot, std::vector<char> &&state, uint64_t bytes,
		std::function<void()> done);
	// The state of a snapshot, read on the calling thread (not the storage's own) in the storage's turn. Nothing:
	// the storage holds no such snapshot, or still_wanted, asked while the read waits, said no.
	std::optional<std::vector<char>> read_snapshot(
		const protocol::ValueName &snapshot, const std::function<bool()> &still_wanted = {}) const;

private:
	// Where a value's bytes are in its log's file.
	struct Extent {
		uint64_t begin = 0;
		uint32_t bytes = 0;
	};
	struct UnwrittenValue {
		protocol::SharedBytes bytes;
		uint64_t job = 0;  // its write, to the storage's thread
	};

	std::string log_path(const protocol::LogId &log) const;
	std::string snapshot_path(const protocol::ValueName &snapshot) const;  // of any range of it
	void load_snapshots();
	// The file to read a snapshot from, of any range of it (not open: there is none).
	common::FileDescriptor open_snapshot(const protocol::ValueName &snapshot) const;
	void read_snapshot_range(
		const protocol::ValueName &range, uint64_t offset, size_t bytes, protocol::Priority priority);
	// The work of writing a range of a fetched snapshot to its file.
	std::function<StorageWork()> snapshot_range_write(
		const protocol::ValueName &range, uint64_t offset, std::vector<char> &&data);
	bool take_unwritten_range(const protocol::RangeWritten &written);
	void name_fetched_snapshot(const protocol::ValueName &snapshot);
	bool wipe_files();
	uint32_t begin_incarnation();
	void load_log_index();
	void load_marks();

	uint64_t add_job(StorageAccess access, protocol::Priority priority, std::function<StorageWork()> start,
		std::function<void()> done, int32_t step = 0);
	void on_write_failed(const std::string &what);
	StorageWork write_log_value(
		const protocol::LogId &log, const protocol::ValueName &name, const std::vector<char> &bytes);
	bool take_unwritten(
		const protocol::LogId &log, const protocol::ValueName &name, const protocol::SharedBytes &bytes);
	std::optional<std::vector<char>> read_log_value(
		const protocol::LogId &log, const protocol::ValueName &name) const;
	std::optional<Extent> find_extent(const protocol::LogId &log, const protocol::ValueName &name) const;

	const std::string dir_;
	StorageThread &storage_thread_;
	Hooks hooks_;
	uint32_t incarnation_ = 0;
	std::vector<protocol::StoredLog> found_logs_;  // as the process started
	std::vector<protocol::RequestMark> found_marks_;
	std::vector<protocol::StoredSnapshot> found_snapshots_;
	std::atomic<bool> is_to_be_wiped_ = false;
	protocol::RequestMarks marks_;  // in the file. Once the process has started, the storage's thread's alone

	mutable std::mutex stored_mutex_;  // guards what the storage holds
	std::set<int> stored_shards_, stored_tables_;
	// The fetched snapshots whose every range is written and whose file waits for its name.
	std::set<protocol::ValueName> unnamed_snapshots_;
	// The fetched ranges that wait to be written: the job of each, by the range and its pull.
	std::map<std::pair<protocol::ValueName, uint64_t>, uint64_t> unwritten_ranges_;

	mutable std::mutex logs_mutex_;  // guards the logs' index, and what is still to be written or deleted
	std::map<protocol::LogId, std::map<protocol::ValueName, Extent>> log_index_;  // the values written
	std::map<protocol::LogId, std::map<protocol::ValueName, UnwrittenValue>> unwritten_;
	std::map<protocol::LogId, int> dropping_;  // the logs dropped whose file is still to be deleted: how often
};

}  // namespace runtime
