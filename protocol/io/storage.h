// What the protocol asks of a node's storage and what the storage answers. The simulator gives every node a made-up
// one, the runtime a real one.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "protocol/base/names.h"
#include "protocol/io/request_marks.h"

namespace protocol {

// A request's header is stored as a log with no stage: the request and its tokens, by name. What the node says of the
// request is its mark.
inline LogId header_log(const RequestId &r) { return LogId{ r, -1 }; }
inline bool of_header(const LogId &id) { return id.stage < 0; }

// A log the storage holds when the process starts, with the names of the values written in it.
struct StoredLog {
	LogId id;
	std::vector<Name> names;
};

// A node's storage: the weights and tables it holds, read for other nodes and written as they are fetched; the
// requests' logs and marks. What is written outlives the process. Reads and writes are done off the node's loop: their
// results come later as Stored inputs, never from within the call. The default implementation keeps nothing.
struct NodeStorage {
	virtual ~NodeStorage() = default;
	// The node learnt from other nodes' echoes that it has lived a later incarnation than its storage records (the
	// storage was wiped). The storage keeps it: the next start takes the one after.
	virtual void incarnation_put(uint32_t) {}
	// Weights and tables, by range (W(q, r), T(g, r)); offset: where the range begins in the whole object; bytes:
	// its size. range_read reads a range for a node that fetches it and answers range_read: ok or not, with the
	// bytes. range_write writes a fetched range and answers range_written. stored(whole) is called once every range
	// of an object is written (whole: its range 0): from then on the storage holds the object, across restarts.
	virtual void range_read(const Name & /*range*/, uint64_t /*offset*/, size_t /*bytes*/) {}
	virtual void range_write(const Name & /*range*/, uint64_t /*offset*/, std::vector<char> &&) {}
	virtual void stored(const Name & /*whole*/) {}
	// Reads R(g, step) for a run's request, for a node that asked for it: the table rows of the last T of `tokens`
	// (the tokens before them are their history, ModelShape::Stage::rows_history). Answers rows_read: ok or not,
	// with the bytes. A storage that does not hold stage g's tables reads none.
	virtual void rows_read(uint32_t /*run_no*/, int /*g*/, int32_t /*step*/, int /*T*/, std::vector<int32_t> && /*tokens*/) {}
	// Appends a value to a log, by name. Values are written in the order put and outlive the process once written;
	// a name put again is not written again. The bytes are shared, not copied: they stay alive until written,
	// whatever the node drops meanwhile. Answers log_written for each value, except for one whose log is dropped
	// before it is written.
	virtual void log_put(const LogId &, const Name &, std::shared_ptr<const std::vector<char>>) {}
	// Reads a value of a log and answers log_read: ok or not, with the bytes. A value not yet written is served
	// from memory. step: a step of this node waits for it (false: another node does).
	virtual void log_read(const LogId &, const Name &, bool /*step*/) {}
	// Drops the whole log, written or not. What is put in it afterwards begins a new log.
	virtual void log_drop(const LogId &) {}
	// Writes a mark, after every value and mark put before it and before every log dropped after it. Answers
	// mark_written for each, in order.
	virtual void mark_put(const RequestMark &) {}
	// each requester's last mark, as of the process's start
	virtual std::vector<RequestMark> marks_held() const { return {}; }
	// A value a log holds could not be read: the storage is corrupt and nothing in it is trusted (a storage that
	// cannot write what it is given does this by itself). The host must wipe it and restart the process, which then
	// comes back as a node with a wiped storage does. That may happen at once, without this call returning, or
	// later: nothing the process does from here on is relied on.
	virtual void restart_emptied() {}
	virtual std::vector<StoredLog> logs_held() const { return {}; }	// as of the process's start
};

// An answer of the storage: one of a node's inputs.
struct Stored {
	enum class What : uint8_t { range_read, range_written, rows_read, log_read, log_written, mark_written } what = What::range_read;
	Name range;			// range_read, range_written: W(q, r) or T(g, r)
	uint32_t run = 0;		// rows_read: the run (RunId::no), the stage and the step
	int stage = -1;
	int32_t step = NONE;
	LogId log;			// log_read, log_written: the log, and the value's name
	Name value;
	RequestMark mark;		// mark_written
	bool ok = true;			// the reads: whether it could be read
	std::vector<char> data;		// ... and its bytes

	static Stored range_read(const Name &range, bool ok, std::vector<char> &&data)
	{
		Stored s{ What::range_read };
		s.range = range, s.ok = ok, s.data = std::move(data);
		return s;
	}
	static Stored range_written(const Name &range)
	{
		Stored s{ What::range_written };
		s.range = range;
		return s;
	}
	static Stored rows_read(uint32_t run, int stage, int32_t step, bool ok, std::vector<char> &&data)
	{
		Stored s{ What::rows_read };
		s.run = run, s.stage = stage, s.step = step, s.ok = ok, s.data = std::move(data);
		return s;
	}
	static Stored log_read(const LogId &log, const Name &value, bool ok, std::vector<char> &&data)
	{
		Stored s{ What::log_read };
		s.log = log, s.value = value, s.ok = ok, s.data = std::move(data);
		return s;
	}
	static Stored log_written(const LogId &log, const Name &value)
	{
		Stored s{ What::log_written };
		s.log = log, s.value = value;
		return s;
	}
	static Stored mark_written(const RequestMark &mark)
	{
		Stored s{ What::mark_written };
		s.mark = mark;
		return s;
	}

private:
	explicit Stored(What what) : what(what) {}
};

}	// namespace protocol
