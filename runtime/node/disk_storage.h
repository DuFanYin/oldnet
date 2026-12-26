// A node's storage, which outlives its process (a device's flash): <dir>/n<id>/ of the plan's run.
//   incarnation     1 the first time the node starts, + 1 each start after
//   stores, tables  the shards and the stages' tables the storage holds (at first the layout's); their bytes are read from the model file, and a
//                   shard's ranges pulled into it or given from it take the device's storage's time and are not kept
//   checkpoints/<lane>_<epoch>_<requester>_<number>_<shard>_<step>   the checkpoints (protocol/base/names.h, CheckpointId),
//                   each written whole or not at all (.tmp, synced, renamed)
//   logs/<requester>_<number>_<stage>   a request's log at a stage (protocol/base/names.h, LogId): its values one after
//                   another, each appended and synced; a value is a header (its bytes' length, 4; its name's kind, round,
//                   slice, stage or shard and step, 12; its bytes' digest, 8; little-endian) and its bytes. Read through
//                   as it starts, which makes the index: from the first value not whole on, a kill cut it short, and it goes
//   emptied         a mark: the storage is to be emptied before the process that finds it reads anything of it (restart_emptied)
// The tables' rows it holds are the model file's, read for the nodes that ask them (rows_read) a read a row.
// Each read and write is a request in the device's storage's queue (device/shared_device.h), of the tier of what waits
// for it, done on the storage's thread, so the loop's thread never waits on the storage; a checkpoint that cannot be
// written, or comes while max_unwritten bytes wait, is a copy less and a line in the log. Anything else that cannot be
// written is what a value that cannot be read is: the storage is emptied and the process starts again (cannot_write).
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "device/shared_device.h"
#include "protocol/io/storage.h"

namespace runtime {

struct DiskStorage : protocol::NodeStorage {
	// max_unwritten: what may wait to be written, checkpoints_unwritten_max (protocol/io/storage.h) of the plan's store and the
	// layout's largest checkpoint (planning/budget.h); 0: one at a time
	// first_stores, first_tables: the shards and the stages' tables the layout has it hold, which it holds at its first start
	DiskStorage(const std::string &dir, int id, const std::set<int> &first_stores, const std::set<int> &first_tables, device::SharedDevice &shared,
		    size_t max_unwritten = 0);
	~DiskStorage() override;		// writes what is still to be written first; its reads go
	uint32_t incarnation = 0;
	std::vector<protocol::StoredCheckpoint> held;	// the checkpoints found at the start
	// Where what it did is told: a checkpoint read, whether it could be, and its bytes (from the storage's thread, or from
	// the caller's for one not written yet: not to call the protocol at once); a checkpoint written (from the storage's
	// thread; one dropped, or put again, before is not told of); a range of a shard's weights or of a stage's tables
	// read, and written (from the storage's thread). Given as it starts, before anything is asked of it
	struct Done {
		std::function<void(const protocol::CheckpointId &c, bool ok, std::vector<char> &&data)> read = {};
		std::function<void(const protocol::CheckpointId &c)> written = {};
		std::function<void(const protocol::Name &range, bool ok, std::vector<char> &&data)> range_read = {};
		std::function<void(const protocol::Name &range)> range_written = {};
		// how the rows of the tables stage g reads are read of the model's files (the compute side's:
		// RealCompute::read_rows; none: it reads none), and where they go, read or not (from the storage's thread)
		std::function<bool(int g, int T, const std::vector<int32_t> &tokens, std::vector<char> &out, uint64_t &rows)> rows_of = {};
		std::function<void(uint32_t run_no, int g, int32_t step, bool ok, std::vector<char> &&data)> rows_read = {};
		// a log's value read (as a checkpoint), and written (from the storage's thread; one whose log was dropped
		// before is not told of)
		std::function<void(const protocol::LogId &log, const protocol::Name &n, bool ok, std::vector<char> &&data)> log_read = {};
		std::function<void(const protocol::LogId &log, const protocol::Name &n)> log_written = {};
		// how the process starts again (restart_emptied), the host's: it does not come back from it
		std::function<void()> restart = {};
	};
	void start(Done d);

	std::set<int> shards() const;	// the shards it holds (from any thread)
	std::set<int> tables() const;	// ... and the stages whose tables
	bool holds(int shard) const;
	bool holds_tables(int g) const;
	void range_read(const protocol::Name &range, uint64_t offset, size_t bytes) override;
	void range_write(const protocol::Name &range, uint64_t offset, std::vector<char> &&data) override;
	void stored(const protocol::Name &whole) override;
	void rows_read(uint32_t run_no, int g, int32_t step, int T, std::vector<int32_t> &&tokens) override;
	bool checkpoint_put(const protocol::CheckpointId &c, std::vector<char> &&data) override;
	bool checkpoint_room(size_t incoming, size_t bytes) const override;
	void checkpoint_read(const protocol::CheckpointId &c, bool start) override;
	void checkpoint_drop(const protocol::CheckpointId &c) override;
	void incarnation_put(uint32_t v) override;	// written in its turn; the next start takes v + 1
	void log_put(const protocol::LogId &log, const protocol::Name &n, std::shared_ptr<const std::vector<char>> bytes) override;
	void log_read(const protocol::LogId &log, const protocol::Name &n, bool step) override;
	void log_drop(const protocol::LogId &log) override;
	// Marked to be emptied, then the process started again (Done::restart): the process that starts next, this way or
	// after a kill, empties it before it reads it, with no thread of the one before left to write into it. From any
	// thread, once: from then on nothing more is written, and nothing told
	void restart_emptied() override;
	std::vector<protocol::StoredLog> logs_held() const override { return logs_found; }

private:
	std::vector<protocol::StoredLog> logs_found;	// as it started
	// where each value written is in its log's file: from, and how many bytes (its header's after it). Of the
	// storage's thread, which writes and deletes the files, and read under wmu
	struct Extent {
		uint64_t at = 0;
		uint32_t bytes = 0;
	};
	std::map<protocol::LogId, std::map<protocol::Name, Extent>> log_index;
	// the values put and not written yet, by log and name: their bytes, and their write's request
	std::map<protocol::LogId, std::map<protocol::Name, std::pair<std::shared_ptr<const std::vector<char>>, uint64_t>>> log_unwritten;
	std::string log_path(const protocol::LogId &log) const;
	void logs_read();	// the logs the storage holds, as it starts: the index, and logs_found
	bool empty();		// nothing left, as a storage wiped; false: its files could not be written
	void cannot_write(const std::string &what);	// it could not be: as one that cannot be read (restart_emptied)
	std::atomic<bool> to_empty = false;		// ... it is to be emptied
	Done done;
	const size_t max_unwritten;
	std::string dir;
	mutable std::mutex mu;		// stores, tables_
	std::set<int> stores, tables_;
	bool set_stores(const std::set<int> &s);	// false: the file not written
	bool set_tables(const std::set<int> &s);
	std::string checkpoint_path(const protocol::CheckpointId &c) const;

	mutable std::mutex wmu;		// unwritten, reading
	// the checkpoints put and not written yet, by path: their bytes (read from memory meanwhile), and their write's request
	std::map<std::string, std::pair<std::shared_ptr<const std::vector<char>>, uint64_t>> unwritten;
	size_t unwritten_bytes = 0;
	std::map<std::string, uint64_t> reading;	// the checkpoints being read, by path: the request
	device::SharedDevice &shared;	// the device whose storage it is (none emulated: as fast as it goes)
	// a request of the storage's of its own: start, the host's work (within the storage's time), and how many reads or
	// writes of how many bytes the device does for it
	uint64_t ask(device::StorageTier tier, std::function<std::pair<uint64_t, uint64_t>()> start, std::function<void()> done);
};

}	// namespace runtime
