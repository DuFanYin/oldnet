// A node's storage, as the runtime's (runtime/node/disk_storage.h): the shards and the stages' tables it holds;
// checkpoints written, and those put and not written yet (read from memory meanwhile, lost with the process); the ranges
// of a shard's weights or of a stage's tables read for the nodes that pull them and written as they are pulled (their
// time taken, their bytes not kept: the stand-in model has none). Every read and write is a request in the device's
// storage's queue (Machine::storage_ask, device/storage.h), of the tier of what waits for it. What the process holds of
// it changes at once; what outlives it (a checkpoint, a log's value, the shards and the tables held, a delete, the
// incarnation), once written. A restart keeps the shards, the tables and what is written; a wipe leaves nothing: the shards' weights and
// the tables are gone too, and come back as the node pulls them.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "simulator/node/machine.h"

namespace simulator {

struct FakeStorage : protocol::NodeStorage {
	struct Unwritten {
		std::vector<char> data;
		uint64_t t = 0, id = 0;		// when put, and its put's number
		uint64_t write = 0;		// its write's request
	};
	std::set<int> shards, tables;				// the shards, and the stages' tables, held, as the process has them
	std::set<int> shards_unwritten, tables_unwritten;	// ... of them, those the storage has not written are held
	bool holds(const protocol::Name &range) const { return (range.kind == protocol::Kind::weights ? shards : tables).count(range.at) > 0; }
	// what node `id` says of this storage where it is not as the layout has it
	protocol::OffLayout said(const protocol::Layout &layout, int id) const
	{
		return layout.off_layout(id, std::set<int32_t>(shards.begin(), shards.end()), std::set<int32_t>(tables.begin(), tables.end()));
	}
	std::map<protocol::CheckpointId, std::pair<std::vector<char>, uint64_t>> flash;	// written: bytes, when put
	std::map<protocol::CheckpointId, Unwritten> unwritten;
	std::set<protocol::CheckpointId> dropping;		// written, and dropped by the process: deleted in the storage's turn
	size_t unwritten_bytes = 0;
	std::map<protocol::CheckpointId, uint64_t> reading;		// being read: its request
	uint64_t puts = 0;
	// The requests' logs: written, by name, their bytes (shared with the node's while it holds them); being written,
	// each with its write's request; dropped by the process, deleted in the storage's turn
	using Bytes = std::shared_ptr<const std::vector<char>>;
	struct LogWrite {
		Bytes bytes;
		uint64_t write = 0, t = 0;	// ... and when it was put
	};
	std::map<protocol::LogId, std::map<protocol::Name, Bytes>> logs, logs_dropping;
	std::map<protocol::LogId, std::map<protocol::Name, LogWrite>> logs_unwritten;
	uint64_t logs_lost = 0;		// the times values of them were gone from it, whoever did it (the oracle's)
	uint64_t log_bytes() const;	// written, and not dropped
	// what a read of a log's value finds: written; or, unwritten too, being written (null: neither)
	Bytes log_value(const protocol::LogId &id, const protocol::Name &n, bool unwritten) const;
	// the last step a value of the request's logs is of, written or being written (NONE: it holds none)

	FakeStorage(SimulationEnvironment &env, Machine &m) : env(env), m(m) {}
	void lose_unwritten();		// the process goes: what was not written, and what it asked of the storage
	void wipe();			// nothing left: the checkpoints written, the shards and the tables
	void forget_logs();		// broken on purpose: the logs it was given gone, written or not, the process not told
	// A read that fails (the fault `unread`): the step of the first value of a log read of it from now on is read no
	// more, its bytes there still, until the storage is wiped
	void unread_next() { unreads = true; }
	// counted for the report: the checkpoints lost so, those refused past the storage's cap, the time reading them back,
	// the incarnations written; and the longest a value of a log was in memory alone, from its put until written
	struct Counts {
		uint64_t checkpoints_lost = 0, checkpoints_refused = 0, read_back_ns = 0, incarnations_learnt = 0, log_unwritten_most_ns = 0;
	};
	Counts counts;

	bool checkpoint_put(const protocol::CheckpointId &k, std::vector<char> &&d) override;
	bool checkpoint_room(size_t incoming, size_t bytes) const override;
	void checkpoint_read(const protocol::CheckpointId &k, bool start) override;
	void checkpoint_drop(const protocol::CheckpointId &k) override;
	void incarnation_put(uint32_t v) override;
	void range_read(const protocol::Name &range, uint64_t offset, size_t bytes) override;
	void range_write(const protocol::Name &range, uint64_t offset, std::vector<char> &&data) override;
	void stored(const protocol::Name &whole) override;
	void rows_read(uint32_t run_no, int g, int32_t step, int T, std::vector<int32_t> &&tokens) override;
	void log_put(const protocol::LogId &id, const protocol::Name &n, Bytes bytes) override;
	void log_read(const protocol::LogId &id, const protocol::Name &n, bool step) override;
	void log_drop(const protocol::LogId &id) override;
	void restart_emptied() override;
	std::vector<protocol::StoredLog> logs_held() const override;

private:
	SimulationEnvironment &env;
	Machine &m;
	void read_done(const protocol::CheckpointId &k, bool ok, std::vector<char> &&data);
	void log_read_done(const protocol::LogId &id, const protocol::Name &n, const Bytes &bytes);
	bool unreads = false;		// the next value read says which step is read no more
	std::optional<std::pair<protocol::LogId, int32_t>> unread;	// ... that step, of that log
	bool reads_no_more(const protocol::LogId &id, const protocol::Name &n);
};

}	// namespace simulator
