// A node's storage, which outlives its process (a device's flash): <dir>/n<id>/ of the plan's run.
//   incarnation     1 the first time the node starts, + 1 each start after
//   stores, tables  the shards and the stages' tables the storage holds (at first the layout's); their bytes are read
//   from the model file, and a
//                   shard's ranges pulled into it or given from it take the device's storage's time and are not kept
//   logs/<requester>_<number>_<stage>   a request's log at a stage (protocol/base/names.h, LogId): its values one after
//                   another, each appended and synced; a value is a header (its bytes' length, 4; its name's kind,
//                   all-reduce, slice, stage or shard and step, 12; its bytes' digest, 8; little-endian) and its bytes.
//                   Read through as it starts, which makes the index: from the first value not whole on, a kill cut it
//                   short, and it goes
//   logs/<requester>_<number>_-1   a request's header, as a log of no stage (protocol/io/storage.h, header_log_id)
//   requests        the requests' marks (protocol/io/request_marks.h), a line of 20 bytes each: the requester, the
//                   number, the step that gives its first token and how many it is to have, 4 each; the digest of
//                   those, 4; little-endian. Appended and synced; written again, each requester's last alone, once it
//                   has grown (RequestMarks::should_compact). From the first line not whole on, a kill cut it short,
//                   and it goes
//   emptied         a mark: the storage is to be emptied before the process that finds it reads anything of it
//   (wipe_and_restart)
// The tables' rows it holds are the model file's, read for the nodes that ask them (read_table_rows) a read a row.
// Each read and write is a request in the device's storage's queue (device/shared_device.h), of the tier of what waits
// for it, done on the storage's thread, so the loop's thread never waits on the storage. What cannot be written is what
// a value that cannot be read is: the storage is emptied and the process starts again (cannot_write).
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
	// first_stores, first_tables: the shards and the stages' tables the layout has it hold, which it holds at its
	// first start
	DiskStorage(const std::string &dir, int id, const std::set<int> &first_stores,
		const std::set<int> &first_tables, device::SharedDevice &shared);
	~DiskStorage() override;  // writes what is still to be written first; its reads go
	uint32_t incarnation = 0;
	// Where what it did is told: a range of a shard's weights or of a stage's tables read, whether it could be, and
	// its bytes, and written (from the storage's thread: not to call the protocol at once). Given as it starts,
	// before anything is asked of it
	struct Done {
		std::function<void(const protocol::ValueName &range, bool ok, std::vector<char> &&data)>
			range_read = {};
		std::function<void(const protocol::ValueName &range)> range_written = {};
		// how the rows of the tables stage g reads are read of the model's files (the compute side's:
		// RealCompute::read_rows; none: it reads none), and where they go, read or not (from the storage's
		// thread)
		std::function<bool(
			int g, int T, const std::vector<int32_t> &tokens, std::vector<char> &out, uint64_t &rows)>
			rows_of = {};
		std::function<void(uint32_t run_no, int g, int32_t step, bool ok, std::vector<char> &&data)>
			rows_read = {};
		// a log's value read, whether it could be, and its bytes (from the storage's thread, or from the
		// caller's for one not written yet), and written (from the storage's thread; one whose log was dropped
		// before is not told of)
		std::function<void(
			const protocol::LogId &log, const protocol::ValueName &n, bool ok, std::vector<char> &&data)>
			log_read = {};
		std::function<void(const protocol::LogId &log, const protocol::ValueName &n)> log_written = {};
		// a request's mark written, in the order they were put (from the storage's thread)
		std::function<void(const protocol::RequestMark &mark)> mark_written = {};
		// how the process starts again (wipe_and_restart), the host's: it does not come back from it
		std::function<void()> restart = {};
	};
	void start(Done d);

	std::set<int> shards() const;  // the shards it holds (from any thread)
	std::set<int> tables() const;  // ... and the stages whose tables
	bool holds(int shard) const;
	bool holds_tables(int tables_stage) const;
	void read_range(const protocol::ValueName &range, uint64_t offset, size_t bytes) override;
	void write_range(const protocol::ValueName &range, uint64_t offset, std::vector<char> &&data) override;
	void mark_object_stored(const protocol::ValueName &whole) override;
	void read_table_rows(
		uint32_t run_number, int stage, int32_t step, int token_count, std::vector<int32_t> &&tokens) override;
	void raise_incarnation(uint32_t v) override;  // written in its turn; the next start takes v + 1
	void append_log(const protocol::LogId &log, const protocol::ValueName &name,
		std::shared_ptr<const std::vector<char>> bytes) override;
	void read_log(const protocol::LogId &log, const protocol::ValueName &name, bool step) override;
	void drop_log(const protocol::LogId &log) override;
	void write_mark(const protocol::RequestMark &mark) override;
	// Marked to be emptied, then the process started again (Done::restart): the process that starts next, this way
	// or after a kill, empties it before it reads it, with no thread of the one before left to write into it. From
	// any thread, once: from then on nothing more is written, and nothing told
	void wipe_and_restart() override;
	std::vector<protocol::StoredLog> stored_logs() const override { return logs_found; }
	std::vector<protocol::RequestMark> stored_marks() const override { return marks_found; }

private:
	std::vector<protocol::StoredLog> logs_found;  // as it started
	std::vector<protocol::RequestMark> marks_found;
	protocol::RequestMarks marks;  // in the file: of the storage's thread, once it has started
	// where each value written is in its log's file: from, and how many bytes (its header's after it). Of the
	// storage's thread, which writes and deletes the files, and read under wmu
	struct Extent {
		uint64_t at = 0;
		uint32_t bytes = 0;
	};
	std::map<protocol::LogId, std::map<protocol::ValueName, Extent>> log_index;
	// the values put and not written yet, by log and name: their bytes, and their write's request
	std::map<protocol::LogId,
		std::map<protocol::ValueName, std::pair<std::shared_ptr<const std::vector<char>>, uint64_t>>>
		log_unwritten;
	std::map<protocol::LogId, int>
		log_dropping;  // ... the logs dropped, their files still to be deleted: how many times
	std::string log_path(const protocol::LogId &log) const;
	void logs_read();   // the logs the storage holds, as it starts: the index, and logs_found
	void marks_read();  // ... and the marks
	bool empty();       // nothing left, as a storage wiped; false: its files could not be written
	void cannot_write(const std::string &what);  // it could not be: as one that cannot be read (wipe_and_restart)
	std::atomic<bool> to_empty = false;          // ... it is to be emptied
	Done done;
	std::string dir;
	mutable std::mutex mu;  // stores, tables_
	std::set<int> stores, tables_;
	bool set_stores(const std::set<int> &s);  // false: the file not written
	bool set_tables(const std::set<int> &s);

	mutable std::mutex wmu;        // the logs' index, those unwritten and those dropping
	device::SharedDevice &shared;  // the device whose storage it is (none emulated: as fast as it goes)
	// a request of the storage's of its own: start, the host's work (within the storage's time), and how many reads
	// or writes of how many bytes the device does for it
	uint64_t ask(protocol::StorageTier tier, std::function<std::pair<uint64_t, uint64_t>()> start,
		std::function<void()> done);
};

}  // namespace runtime
