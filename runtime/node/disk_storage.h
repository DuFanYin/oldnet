// A node's storage, which outlives its process (a device's flash): <dir>/n<id>/ of the plan's run.
//   incarnation     1 the first time the node starts, + 1 each start after
//   stores          the shards the storage holds (at first the layout's); their bytes are read from the model file
//   checkpoints/<request_id>_<shard>_<step>   the checkpoints, each written whole or not at all (.tmp, synced, renamed)
// A thread of its own writes, deletes and reads back the checkpoints in order, each in its turn on the device's storage
// (device/shared_device.h), so the loop's thread never waits on the storage; a checkpoint that cannot be written, or comes while max_unwritten
// bytes wait, is a copy less and a line in the log.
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

#include "device/shared_device.h"
#include "protocol/io.h"

namespace runtime {

struct DiskStorage : protocol::NodeStorage {
	DiskStorage(const std::string &dir, int id, const std::set<int> &first_stores, device::SharedDevice &shared);
	~DiskStorage() override;		// writes what is still to be written first; a read under way stops
	uint32_t incarnation = 0;
	std::vector<protocol::StoredCheckpoint> held;	// the checkpoints found at the start
	// told (from the writer's thread) of a checkpoint written in slow_write_ns or more, or not written
	std::function<void(const std::string &)> log;
	// told of a checkpoint read, whether it could be, and its bytes: from the writer's thread, or from the
	// caller's for one not written yet (so it must not call the protocol at once: node.cpp posts it to the loop)
	std::function<void(uint32_t request_id, int shard, int32_t step, bool ok, std::vector<char> &&data)> read_done;
	// told of a checkpoint written (from the writer's thread): one dropped, or put again, before is not
	std::function<void(uint32_t request_id, int shard, int32_t step)> written_done;
	static constexpr uint64_t slow_write_ns = 100000000;
	// what may wait to be written (more than one checkpoint): a node sets it, checkpoints_unwritten_max
	// (protocol/io.h) of its plan's store and the layout's largest checkpoint (runtime/node/budget.h); until then one
	// at a time
	size_t max_unwritten = 0;

	std::set<int> shards() const;	// the shards it holds (from any thread)
	bool holds(int shard) const;	// ...
	void add_shard(int shard);	// a shard fetched (the loop's thread)
	bool checkpoint_put(uint32_t request_id, int shard, int32_t step, std::vector<char> &&data) override;
	bool checkpoint_room(size_t incoming, size_t bytes) const override;
	void checkpoint_read(uint32_t request_id, int shard, int32_t step) override;
	void checkpoint_drop(uint32_t request_id, int shard, int32_t step) override;
	void incarnation_put(uint32_t v) override;	// written at once; the next start takes v + 1

private:
	std::string dir;
	mutable std::mutex mu;		// stores
	std::set<int> stores;
	void set_stores(const std::set<int> &s);
	std::string checkpoint_path(uint32_t request_id, int shard, int32_t step) const;

	// the writer's work, in order: a checkpoint to write (data) or a file to delete (no data). A checkpoint
	// dropped, or put again, before it is written is not written (its id is no longer the path's). The
	// reads asked go first.
	struct StorageRead {
		uint32_t request_id = 0;
		int shard = -1;
		int32_t step = -1;
	};
	std::deque<StorageRead> reads;
	struct StorageOp {
		uint64_t id = 0;
		std::string path;
		std::shared_ptr<const std::vector<char>> data;
		uint32_t request_id = 0;	// the checkpoint's (a write's)
		int shard = -1;
		int32_t step = -1;
	};
	mutable std::mutex wmu;
	std::condition_variable wcv;
	std::deque<StorageOp> ops;
	std::map<std::string, std::pair<uint64_t, std::shared_ptr<const std::vector<char>>>> unwritten;
	size_t unwritten_bytes = 0;
	uint64_t next_id = 0;
	bool stop = false;
	std::thread writer;
	void write_loop();
	device::SharedDevice &shared;	// the device whose storage it is (none emulated: as fast as it goes)
	bool until_or_end(uint64_t until);	// waits until then on the device's clock; false if the store ended meanwhile
};

}	// namespace runtime
