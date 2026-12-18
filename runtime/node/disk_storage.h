// A node's storage, which outlives its process (a device's flash): <dir>/n<id>/ of the plan's run.
//   incarnation     1 the first time the node starts, + 1 each start after
//   stores          the shards the storage holds (at first the layout's); the bytes
//                   themselves are all read from the plan's one model file
//   checkpoints/<req_id>_<shard>_<step>   the checkpoints (protocol/node/kv_cache/stored_checkpoints.h); written whole or
//                   not at all (written to a .tmp file, synced, renamed into place; a .tmp left by a process killed
//                   while writing is deleted at the next start). With the plan's storage (storage_mbs, storage_ms),
//                   a checkpoint takes at least the storage's latency and its bytes at its rate to write, and to read
//                   back.
//
// The checkpoints are written and deleted by a thread of their own, in the order they were put and
// dropped: the loop's thread does not wait on the storage to write. A checkpoint step writes a checkpoint on
// each node and those of the shards it stores, and the kernel holds a writer to the rate
// the storage takes it: written on the loop's thread, the writes held it for seconds and its client
// took the node for gone (runs 1210-114221-e4-n120-c16, 1210-121758). A checkpoint not written yet is
// read from memory; one that could not be written, or put while more than max_unwritten bytes wait
// (the storage slower than the checkpoints come), is a copy less (a matter of budget), and a line in the
// log. A written checkpoint's pages leave the page cache once on the storage (they are charged to the
// node's memory). A checkpoint is read back (to answer for it, or to start from it) by the same thread,
// before the writes waiting: the loop's thread does not wait for the storage to read either; it is
// told by read_done. The store's end (its node's) writes what is still to be written, at the storage's rate
// (the writes waiting are bounded: max_unwritten), and cuts a read short: no one waits for it then.
#pragma once
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "device/device.h"
#include "protocol/io.h"

namespace runtime {

struct DiskStorage : protocol::NodeStorage {
	DiskStorage(const std::string &dir, int id, const std::set<int> &first_stores, base::StorageSpec storage = {});
	~DiskStorage() override;		// writes what is still to be written first; a read under way stops
	uint32_t incarnation = 0;
	std::vector<protocol::StoredCheckpoint> held;	// the checkpoints found at the start
	// told (from the writer's thread) of a checkpoint written in SLOW_WRITE_NS or more, or not written
	std::function<void(const std::string &)> log;
	// told of a checkpoint read, whether it could be, and its bytes: from the writer's thread, or from the
	// caller's for one not written yet (so it must not call the protocol at once: node.cpp posts it to the loop)
	std::function<void(uint32_t req_id, int shard, int32_t step, bool ok, std::vector<char> &&data)> read_done;
	// told of a checkpoint written (from the writer's thread): one dropped, or put again, before is not
	std::function<void(uint32_t req_id, int shard, int32_t step)> written_done;
	static constexpr uint64_t SLOW_WRITE_NS = 100000000;
	// what may wait to be written (more than one checkpoint): a node sets it, checkpoints_unwritten_max
	// (protocol/io.h) of its plan's store and the layout's largest checkpoint (layout/node_budget.h); until then one
	// at a time
	size_t max_unwritten = 0;

	std::set<int> shards() const;	// the shards it holds (from any thread)
	bool holds(int shard) const;	// ...
	void add_shard(int shard);	// a shard fetched (the loop's thread)
	bool checkpoint_put(uint32_t req_id, int shard, int32_t step, std::vector<char> &&data) override;
	bool checkpoint_room(size_t coming, size_t bytes) const override;
	void checkpoint_read(uint32_t req_id, int shard, int32_t step) override;
	void checkpoint_drop(uint32_t req_id, int shard, int32_t step) override;
	void incarnation_kept(uint32_t v) override;	// written at once; the next start takes v + 1
	size_t waiting() const;		// checkpoints put and not written yet
	void flush();			// returns once every checkpoint put and drop before it is done
	// for the tests: the writer takes nothing more while held; the checkpoints it has written
	void hold_writer(bool on);
	uint64_t written() const;

private:
	std::string dir;
	mutable std::mutex mu;		// stores
	std::set<int> stores;
	void set_stores(const std::set<int> &s);
	std::string checkpoint_path(uint32_t req_id, int shard, int32_t step) const;

	// the writer's work, in order: a checkpoint to write (data) or a file to delete (no data). A checkpoint
	// dropped, or put again, before it is written is not written (its id is no longer the path's). The
	// reads asked go first.
	struct StorageRead {
		uint32_t req_id = 0;
		int shard = -1;
		int32_t step = -1;
	};
	std::deque<StorageRead> reads;
	struct StorageOp {
		uint64_t id = 0;
		std::string path;
		std::shared_ptr<const std::vector<char>> data;
		uint32_t req_id = 0;	// the checkpoint's (a write's)
		int shard = -1;
		int32_t step = -1;
	};
	mutable std::mutex wmu;
	std::condition_variable wcv, done_cv;
	std::deque<StorageOp> ops;
	std::map<std::string, std::pair<uint64_t, std::shared_ptr<const std::vector<char>>>> unwritten;
	size_t unwritten_bytes = 0;
	uint64_t next_id = 0, done_id = 0, n_written = 0;
	bool stop = false, held_ = false;
	std::thread writer;
	void write_loop();
	base::StorageSpec storage;	// (none: as fast as it goes)
	void at_rate(uint64_t t0, size_t bytes) const;	// waits until a write of bytes would be done, from t0
	bool read_at_rate(uint64_t t0, size_t bytes);	// a read's: false if the store ended meanwhile
};

}	// namespace runtime
