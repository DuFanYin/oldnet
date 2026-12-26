// What the protocol asks of a node's storage, and what the storage answers. The simulation (simulator/) gives every node
// a made-up one, the runtime (runtime/) a real one.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

// a log the storage holds when the process starts, with the names of the values written in it
struct StoredLog {
	LogId id;
	std::vector<Name> names;
};

// What the protocol asks of the node's storage: the checkpoints of requests' KV caches (docs/protocol.md, "Checkpoints"),
// the shards' weights ("Shards"), the tables' rows a node holds read for others ("Tables"), and the requests' logs. They
// outlive the process. The defaults keep nothing.
// A storage that writes them later takes one while no more than checkpoints_unwritten_max bytes would wait to be
// written: a checkpoint step's, one of each shard the node stores (store), of the largest checkpoint (checkpoint_most),
// for each lane.
inline size_t checkpoints_unwritten_max(int lanes, int store, size_t checkpoint_most)
{
	return (size_t)(lanes > 1 ? lanes : 1) * (size_t)(store > 1 ? store : 1) * checkpoint_most;
}
struct NodeStorage {
	virtual ~NodeStorage() = default;
	// takes the checkpoint; false: not kept (the protocol does not say it holds it). A storage may write it
	// later: a read has it meanwhile
	virtual bool checkpoint_put(const CheckpointId &, std::vector<char> &&) { return false; }
	// whether it would take a checkpoint of `bytes`, put after those waiting to be written and `coming` bytes of others
	// put before it (the copies coming to the node), as checkpoint_put takes one: none waits nor comes, or all of
	// them within its cap; one that writes at once has room
	virtual bool checkpoint_room(size_t /*incoming*/, size_t /*bytes*/) const { return false; }
	// reads a checkpoint off the node's loop, so that a slow storage holds up no message and no step; the
	// node is told by RunExchange::checkpoint_read, later (never from within this call), whether it
	// could be read, and its bytes. start: this node starts from it, a step waits for it (else another node does,
	// or a copy: device/storage.h, StorageTier); asked again with start, one being read goes as such
	virtual void checkpoint_read(const CheckpointId &, bool /*start*/) {}
	virtual void checkpoint_drop(const CheckpointId &) {}
	// (a checkpoint put is written: the node is told as its storage answers (Node::input), later, never from
	// within checkpoint_put; one dropped or put again before it is written is not told of)
	// the node's life learnt of the others' echoes, greater than its storage had (it was wiped): kept for its next start,
	// which takes the one after it
	virtual void incarnation_put(uint32_t) {}
	// What a storage holds from the start, a shard's weights and the tables a stage reads, in ranges (W(q, r), T(g, r):
	// `bytes` of them from `offset`): read off the node's loop for the nodes that pull them (the node is told by
	// WeightsExchange::read_done, later, whether it could be, and its bytes), and written as they are pulled into it (told
	// as its storage answers (Node::input), later); once every range of one is written, stored (whole: its range 0): the storage holds
	// it from then on, and outlives the process with it
	virtual void range_read(const Name & /*range*/, uint64_t /*offset*/, size_t /*bytes*/) {}
	virtual void range_write(const Name & /*range*/, uint64_t /*offset*/, std::vector<char> &&) {}
	virtual void stored(const Name & /*whole*/) {}
	// The rows of the tables stage g reads (R(g, step) of a run's request), of the last T of these tokens (those before
	// them: their history, ModelShape::Stage::rows_history), read off the node's loop for a node that asked them (the node is
	// told by RunExchange::rows_read, later, whether they could be, and their bytes); a storage that holds no such tables
	// reads none
	virtual void rows_read(uint32_t /*run_no*/, int /*g*/, int32_t /*step*/, int /*T*/, std::vector<int32_t> && /*tokens*/) {}
	// A request's log at a stage (LogId): values by name, written in their turn, one after another; once written they
	// outlive the process. A name put again is not written again. The bytes are shared, not copied: they stay until
	// written, whatever the node lets go of meanwhile. The node is told of each written as its storage answers
	// (Node::input), later, never from within log_put; of one whose log is dropped before it is written it is not
	virtual void log_put(const LogId &, const Name &, std::shared_ptr<const std::vector<char>>) {}
	// reads a value of a log off the node's loop (the node is told, later, never from within this call, whether it
	// could be read, and its bytes): one not written yet of memory. step: a step of the node waits for it (else another
	// node does)
	virtual void log_read(const LogId &, const Name &, bool /*step*/) {}
	virtual void log_drop(const LogId &) {}	// the whole log, written or not
	// A value a log holds could not be read: the storage is no longer what it was given to keep, and nothing in it is
	// trusted. (One that cannot write what it is given is no better, and does this of itself.) The host is to empty it
	// whole and start the process again, as a node whose storage was wiped comes back. At once, never coming back from
	// this call, or later: nothing the process does from here on is counted on
	virtual void restart_emptied() {}
	virtual std::vector<StoredLog> logs_held() const { return {}; }	// as the process started
};

// a checkpoint the storage holds when the process starts, with when it was put there
struct StoredCheckpoint {
	CheckpointId id;
	uint64_t t = 0;
};

// the storage answers: one of a node's inputs (Node::input)
struct Stored {
	enum class What : uint8_t { checkpoint_read, checkpoint_written, range_read, range_written, rows_read, log_read, log_written } what = What::checkpoint_written;
	CheckpointId checkpoint;	// checkpoint_read, checkpoint_written
	Name range;			// range_read, range_written: W(q, r) or T(g, r)
	uint32_t run = 0;		// rows_read: the run (RunId::no), the stage and the step
	int stage = -1;
	int32_t step = NONE;
	LogId log;			// log_read, log_written: the log, and the value's name
	Name value;
	bool ok = true;			// the reads: whether it could be read
	std::vector<char> data;		// ... and its bytes

	static Stored checkpoint_read(const CheckpointId &c, bool ok, std::vector<char> &&data)
	{
		Stored s{ What::checkpoint_read };
		s.checkpoint = c, s.ok = ok, s.data = std::move(data);
		return s;
	}
	static Stored checkpoint_written(const CheckpointId &c)
	{
		Stored s{ What::checkpoint_written };
		s.checkpoint = c;
		return s;
	}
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

private:
	explicit Stored(What what) : what(what) {}
};

}	// namespace protocol
