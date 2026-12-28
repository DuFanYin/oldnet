// What the protocol asks of a node's storage, and the answers. The simulator has a fake one, the runtime a real one.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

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

// What waits for an access to the storage. The storage serves the accesses in this order, the first tier first.
enum class StorageTier : uint8_t {
	// A step waits for it, of this node or of another one: table rows, or a logged value that this node's step
	// needs.
	step = 0,
	// The next step waits for it: a value or a mark written, a log dropped. A node begins no step while the writes
	// of its log are behind (max_unwritten_steps in protocol/serving/log.h).
	log = 1,
	// Another node waits for it, or a load: a range of weights or a logged value read for another node, a shard
	// loaded.
	others = 2,
	// Nothing waits for it soon: any other write.
	write = 3,
};
inline constexpr bool is_write(StorageTier tier) { return tier == StorageTier::log || tier == StorageTier::write; }
// Whether the accesses of this tier have one part each in turn, so that a load does not hold up what is read for
// others. The accesses of the other tiers are done in the order they were asked: so a value put later is never in
// storage without the values put before it, wherever the writes stop.
inline constexpr bool takes_turns(StorageTier tier) { return tier == StorageTier::others; }

// A node's storage: weights and tables, and the requests' logs and marks. What is written outlives the process. Reads
// and writes happen off the node's loop. Their results come later as StorageAnswer inputs, never from within the call.
struct NodeStorage {
	virtual ~NodeStorage() = default;

	// ---- what the process finds as it starts
	virtual std::vector<StoredLog> stored_logs() const = 0;
	virtual std::vector<RequestMark> stored_marks() const = 0;  // each requester's last
	// The node learnt from other nodes that it has lived a later incarnation than its storage records: the storage
	// was wiped. The storage keeps this number, and the next start takes the one after it.
	virtual void raise_incarnation(uint32_t incarnation) = 0;

	// ---- weights and tables
	// All in ranges. offset: where the range begins in the whole object. read_range reads a range for another node
	// and answers RangeRead. write_range writes a fetched range and answers RangeWritten.
	// record_object_stored is called once every range of an object is written (whole: its range 0). Once that is
	// written too, the storage holds the object across restarts.
	virtual void read_range(const ValueName &range, uint64_t offset, size_t bytes) = 0;
	virtual void write_range(const ValueName &range, uint64_t offset, std::vector<char> &&bytes) = 0;
	virtual void record_object_stored(const ValueName &object) = 0;
	// Reads the table rows of the last token_count of `tokens`. rows: their name. The tokens before them are their
	// history (ModelShape::StageShape::row_history_tokens). Answers RowsRead, not ok if the storage does not
	// hold the stage's tables.
	virtual void read_table_rows(const ValueName &rows, int token_count, std::vector<int32_t> &&tokens) = 0;

	// ---- the requests' logs and marks
	// Appends a value to a log. Values are written in the order they were appended. A name appended again is not
	// written again. The bytes are shared, not copied: they stay alive until written, whatever the node drops
	// meanwhile. Answers LogWritten for each value written; there is none if the log is dropped first.
	virtual void append_log(
		const LogId &log, const ValueName &value, std::shared_ptr<const std::vector<char>> bytes) = 0;
	// Reads a value of a log and answers LogRead. A value not yet written is served from memory. is_for_step: a
	// step of this node waits for it (false: another node does).
	virtual void read_log(const LogId &log, const ValueName &value, bool is_for_step) = 0;
	// Drops the whole log, written or not. What is appended to it afterwards begins an empty one.
	virtual void drop_log(const LogId &log) = 0;
	// Writes a mark. It is written after every value and mark put before it, and before a log dropped after it is
	// gone. Answers MarkWritten for each, in order.
	virtual void write_mark(const RequestMark &mark) = 0;

	// ---- what cannot be read
	// A value that a log holds could not be read: the storage is corrupt, and nothing in it is trusted. The host
	// must wipe it and restart the process. This may happen at once, without the call returning, or later: nothing
	// the process does from here on counts. A storage that cannot write what it is given does the same by itself.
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
