// What the protocol asks of a node's storage, and the answers. The simulator has a fake one, the runtime a real one.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "protocol/base/names.h"
#include "protocol/io/request_marks.h"

namespace protocol {

// A request's headers are stored as a log with no stage: the request and its tokens, by name. What the node says of the
// request is stored apart, as its mark (RequestMark).
inline LogId header_log_id(const RequestId &request) { return LogId{ .request = request, .stage = no_stage }; }
inline bool is_header_log(const LogId &id) { return id.stage == no_stage; }

// A log that the storage holds when the process starts, and the values written in it.
struct StoredLog {
	LogId id;
	std::vector<ValueName> names;
};

// What waits for a request to the storage. The storage is given to the requests in this order, the first tier first.
enum class StorageTier : uint8_t {
	// A step waits for it: table rows, for this node or for another one.
	step = 0,
	// The next step waits for it: a value or a mark written, a log dropped. A node begins no step while the writes
	// of its log are behind (max_unwritten_steps in serving/log.h). These writes are few and short, so what they go
	// before hardly waits.
	log = 1,
	// Another node waits for it, or a load: a range of weights or a logged value read for another node, a shard
	// loaded. What is read for others goes no faster than the uplink sends it. So a load beside it takes little
	// longer.
	others = 2,
	// Nothing waits for it soon: any other write.
	write = 3,
};
inline constexpr bool is_write(StorageTier tier) { return tier == StorageTier::log || tier == StorageTier::write; }
// Whether requests of this tier have one piece each in turn. A load takes long, and what is read for others would wait
// for all of it. Requests of the other tiers are done in the order they were asked: so a value put later is never in
// storage without the values put before it, wherever the writes stop.
inline constexpr bool takes_turns(StorageTier tier) { return tier == StorageTier::others; }

// A node's storage: weights and tables, and the requests' logs and marks. What is written outlives the process. Reads
// and writes happen off the node's loop. Their results come later as StorageAnswer inputs, never from within the call.
// The default implementation keeps nothing.
struct NodeStorage {
	virtual ~NodeStorage() = default;

	// ---- what the process finds as it starts
	virtual std::vector<StoredLog> stored_logs() const { return {}; }
	virtual std::vector<RequestMark> stored_marks() const { return {}; }  // each requester's last
	// The node learnt from other nodes that it has lived a later incarnation than its storage records: the storage
	// was wiped. The storage keeps this number, and the next start takes the one after it.
	virtual void raise_incarnation(uint32_t) {}

	// ---- weights and tables
	// All in ranges. offset: where the range begins in the whole object. read_range reads a range for another node
	// and answers `range_read`. write_range writes a fetched range and answers `range_written`. mark_object_stored
	// is called once every range of an object is written (whole: its range 0). From then on the storage holds the
	// object, across restarts.
	virtual void read_range(const ValueName & /*range*/, uint64_t /*offset*/, size_t /*bytes*/) {}
	virtual void write_range(const ValueName & /*range*/, uint64_t /*offset*/, std::vector<char> &&) {}
	virtual void mark_object_stored(const ValueName & /*whole*/) {}
	// Reads the table rows of the last token_count of `tokens`, for a step of a run. The tokens before them are
	// their history (ModelShape::StageShape::row_history_tokens). Answers `rows_read`, not ok if the storage does
	// not hold the stage's tables.
	virtual void read_table_rows(uint32_t /*run_number*/, int /*stage*/, int32_t /*step*/, int /*token_count*/,
		std::vector<int32_t> && /*tokens*/)
	{
	}

	// ---- the requests' logs and marks
	// Appends a value to a log. Values are written in the order they were appended. A name appended again is not
	// written again. The bytes are shared, not copied: they stay alive until written, whatever the node drops
	// meanwhile. Answers `log_written` for each value, unless its log is dropped before it is written.
	virtual void append_log(const LogId &, const ValueName &, std::shared_ptr<const std::vector<char>>) {}
	// Reads a value of a log and answers `log_read`. A value not yet written is served from memory. is_for_step: a
	// step of this node waits for it (false: another node does).
	virtual void read_log(const LogId &, const ValueName &, bool /*is_for_step*/) {}
	// Drops the whole log, written or not. What is appended to it afterwards begins a new log.
	virtual void drop_log(const LogId &) {}
	// Writes a mark. It is written after every value and mark put before it, and before any log dropped after it
	// takes effect. Answers `mark_written` for each, in order.
	virtual void write_mark(const RequestMark &) {}

	// ---- what cannot be read
	// A value that a log holds could not be read: the storage is corrupt, and nothing in it is trusted. The host
	// must wipe it and restart the process, which then comes back like any node with a wiped storage. This may
	// happen at once, without the call returning, or later: nothing the process does from here on counts. A storage
	// that cannot write what it is given does the same by itself.
	virtual void wipe_and_restart() {}
};

// An answer of the storage: one of a node's inputs.
struct StorageAnswer {
	enum class Kind : uint8_t { range_read, range_written, rows_read, log_read, log_written, mark_written };
	Kind kind = Kind::range_read;
	ValueName range;   // range_read, range_written
	uint32_t run = 0;  // rows_read: the run (RunId::number), stage and step
	int stage = no_stage;
	int32_t step = no_step;
	LogId log;  // log_read, log_written: the log and the value
	ValueName value;
	RequestMark mark;        // mark_written
	bool ok = true;          // the reads: whether it could be read
	std::vector<char> data;  // the reads: the bytes

	static StorageAnswer range_read(const ValueName &range, bool ok, std::vector<char> &&data)
	{
		StorageAnswer answer{ Kind::range_read };
		answer.range = range;
		answer.ok = ok;
		answer.data = std::move(data);
		return answer;
	}
	static StorageAnswer range_written(const ValueName &range)
	{
		StorageAnswer answer{ Kind::range_written };
		answer.range = range;
		return answer;
	}
	static StorageAnswer rows_read(uint32_t run, int stage, int32_t step, bool ok, std::vector<char> &&data)
	{
		StorageAnswer answer{ Kind::rows_read };
		answer.run = run;
		answer.stage = stage;
		answer.step = step;
		answer.ok = ok;
		answer.data = std::move(data);
		return answer;
	}
	static StorageAnswer log_read(const LogId &log, const ValueName &value, bool ok, std::vector<char> &&data)
	{
		StorageAnswer answer{ Kind::log_read };
		answer.log = log;
		answer.value = value;
		answer.ok = ok;
		answer.data = std::move(data);
		return answer;
	}
	static StorageAnswer log_written(const LogId &log, const ValueName &value)
	{
		StorageAnswer answer{ Kind::log_written };
		answer.log = log;
		answer.value = value;
		return answer;
	}
	static StorageAnswer mark_written(const RequestMark &mark)
	{
		StorageAnswer answer{ Kind::mark_written };
		answer.mark = mark;
		return answer;
	}

private:
	explicit StorageAnswer(Kind what)
		: kind(what)
	{
	}
};

}  // namespace protocol
