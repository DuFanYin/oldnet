// What the protocol asks of a node's storage, and the answers. The simulator has a fake one, the runtime a real one.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

#include "protocol/base/bytes.h"
#include "protocol/base/names.h"
#include "protocol/io/request_marks.h"

namespace protocol {

// A request's headers are stored as a log with no stage: the request and its tokens, by name.
inline LogId header_log_id(const RequestId &request) { return LogId{ .request = request, .stage = no_stage }; }
inline bool is_header_log(const LogId &id) { return id.stage == no_stage; }

// A log that the storage holds when the process starts, and the values written in it.
struct StoredLog {
	LogId id;
	std::vector<ValueName> names;
};

// A snapshot that the storage holds whole when the process starts (its range 0), and its size.
struct StoredSnapshot {
	ValueName snapshot;
	uint64_t bytes = 0;
};

// Each access has the priority of what waits for it, and the storage serves the highest first.
// - step: a step waits for what is read, one of this node or of a node that this one is to give the value to. A step
//   has a bounded number of these, so they may go before all else. Those of an earlier step go before those of a later
//   one, which is only read ahead (storage_step).
// - unpaired_step: steps wait for these too, but no bound of a step holds for them: what is read for the steps of any
//   other node, and what a log is given to write (log_write_priority). They are done in the order they were asked, so
//   neither holds up the other for longer than what waits of it.
// - background: a shard loaded, a snapshot read to make a KV cache from, and what a node writes of the first copy that
//   it pulls. (What is read for another node has the priority of that node's ask.)
// - extra_copy: copies of these beyond the first, read or written, and the snapshots that the node saves.
//
// The next step waits for the values and marks put in the logs: with max_unwritten_steps (protocol/serving/log.h) not
// yet written, a node begins none.
inline constexpr Priority log_write_priority = Priority::unpaired_step;
// Of the read of a whole shard for the compute side. It is one access of many turns: nothing of a lower priority is
// read before its end.
inline constexpr Priority load_priority = Priority::background;
// Whether the accesses of this priority have one part each in turn, so that a load does not hold up what is read for
// others. Those of another priority are done in the order they were asked: so a value put later is never in storage
// without the values put before it, wherever the writes stop.
inline constexpr bool takes_turns(Priority priority) { return priority == Priority::background; }
// The step that orders an access among those of its priority: 0 where the order in which they were asked is kept.
inline int32_t storage_step(Priority priority, const ValueName &name)
{
	return priority == Priority::step ? std::max(name.step, 0) : 0;
}

// A node's storage: weights and tables, the requests' logs and marks, and snapshots of KV caches. What is written
// outlives the process. Reads and writes happen off the node's loop. Their results come later as StorageAnswer inputs,
// never from within the call.
struct NodeStorage {
	virtual ~NodeStorage() = default;

	// ---- what the process finds as it starts
	virtual std::vector<StoredLog> stored_logs() const = 0;
	virtual std::vector<RequestMark> stored_marks() const = 0;  // each requester's last
	// The node learnt from other nodes that it has lived a later incarnation than its storage records: the storage
	// was wiped. The storage keeps this number, and the next start takes the one after it.
	virtual void raise_incarnation(uint32_t incarnation) = 0;

	// ---- weights, tables and snapshots
	// All in ranges (is_range). offset: where the range begins in the whole object. read_range reads a range for
	// another node and answers RangeRead. write_range writes a fetched range and answers RangeWritten with `pull`,
	// the pull that the range is of. priority: of the ask, or of the fetch. record_object_stored is called once
	// every range of an object is written (whole: its range 0): from then on the storage gives its ranges, and once
	// that is written too, it holds the object across restarts.
	virtual void read_range(const ValueName &range, uint64_t offset, size_t bytes, Priority priority) = 0;
	virtual void write_range(const ValueName &range, uint64_t offset, std::vector<char> &&bytes, uint64_t pull,
		Priority priority) = 0;
	virtual void record_object_stored(const ValueName &object) = 0;
	// Drops a snapshot that the storage holds whole.
	virtual void drop_object(const ValueName &object) = 0;
	// Drops the ranges of an object whose pull was given up, those written and those that wait to be; each of the
	// latter is answered as if it were written. An object of that name that the storage holds whole stays.
	virtual void drop_written_ranges(const ValueName &object) = 0;
	// Reads the table rows of the last token_count of `tokens`. rows: their name. The tokens before them are their
	// history (ModelShape::StageShape::row_history_tokens). Answers RowsRead, not ok if the storage does not
	// hold the stage's tables.
	virtual void read_table_rows(
		const ValueName &rows, int token_count, std::vector<int32_t> &&tokens, Priority priority) = 0;

	// ---- snapshots of KV caches
	// Those it holds whole: a fetched one from record_object_stored on, a saved one from the compute side's answer.
	virtual std::vector<StoredSnapshot> stored_snapshots() const = 0;

	// ---- the requests' logs and marks
	// Appends a value to a log, at log_write_priority for a value of a step, or at Priority::background for one
	// backfilled or pulled with a snapshot. The values of a step are written in the order they were appended. A
	// name appended again is not written again. The bytes are shared, not copied: they stay alive until written,
	// whatever the node drops meanwhile. Answers LogWritten for each value written; there is none if the log is
	// dropped first.
	virtual void append_log(const LogId &log, const ValueName &value, SharedBytes bytes, Priority priority) = 0;
	// Reads a value of a log and answers LogRead. A value not yet written is served from memory.
	virtual void read_log(const LogId &log, const ValueName &value, Priority priority) = 0;
	// Drops the whole log, written or not. What is appended to it afterwards begins an empty one.
	virtual void drop_log(const LogId &log) = 0;
	// Writes a mark. It is written after every value of a step and every mark put before it, and before a log
	// dropped after it is gone. Answers MarkWritten for each, in order.
	virtual void write_mark(const RequestMark &mark) = 0;

	// ---- what cannot be read
	// A value that a log holds, or a range of an object, could not be read: the storage is corrupt, and nothing in
	// it is trusted. The host must wipe it and restart the process. This may happen at once, without the call
	// returning, or later: nothing the process does from here on counts. A storage that cannot write what it is
	// given does the same by itself.
	virtual void wipe_and_restart() = 0;
};

// An answer of the storage: one of a node's inputs. It is one of these. ok: whether it could be read.
struct RangeRead {
	ValueName range;
	bool ok = true;
	std::vector<char> data;
};
struct RangeWritten {
	ValueName range;
	uint64_t pull = 0;  // as write_range was given it
};
struct RowsRead {
	ValueName rows;
	bool ok = true;
	std::vector<char> data;
};
struct LogRead {
	LogId log;
	ValueName value;
	bool ok = true;
	std::vector<char> data;
};
struct LogWritten {
	LogId log;
	ValueName value;
};
struct MarkWritten {
	RequestMark mark;
};
using StorageAnswer = std::variant<RangeRead, RangeWritten, RowsRead, LogRead, LogWritten, MarkWritten>;

}  // namespace protocol
