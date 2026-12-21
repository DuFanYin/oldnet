// A node's storage, which outlives its process (a device's flash): <dir>/n<id>/ of the plan's run.
//   incarnation     1 the first time the node starts, + 1 each start after
//   stores          the shards the storage holds (at first the layout's); their bytes are read from the model file, and a
//                   shard's ranges pulled into it or given from it take the device's storage's time and are not kept
//   checkpoints/<request_id>_<shard>_<step>   the checkpoints, each written whole or not at all (.tmp, synced, renamed)
// The tables' rows it holds are the model file's, read for the nodes that ask them (rows_read) a read a row.
// Each read and write is a request in the device's storage's queue (device/shared_device.h), of the tier of what waits
// for it, done on the storage's thread, so the loop's thread never waits on the storage; a checkpoint that cannot be
// written, or comes while max_unwritten bytes wait, is a copy less and a line in the log.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "device/shared_device.h"
#include "protocol/io.h"

namespace runtime {

struct DiskStorage : protocol::NodeStorage {
	// max_unwritten: what may wait to be written, checkpoints_unwritten_max (protocol/io.h) of the plan's store and the
	// layout's largest checkpoint (runtime/node/budget.h); 0: one at a time
	DiskStorage(const std::string &dir, int id, const std::set<int> &first_stores, device::SharedDevice &shared,
		    size_t max_unwritten = 0);
	~DiskStorage() override;		// writes what is still to be written first; its reads go
	uint32_t incarnation = 0;
	std::vector<protocol::StoredCheckpoint> held;	// the checkpoints found at the start
	// Where what it did is told: a checkpoint read, whether it could be, and its bytes (from the storage's thread, or from
	// the caller's for one not written yet: not to call the protocol at once); a checkpoint written (from the storage's
	// thread; one dropped, or put again, before is not told of); a shard's range read, and written (from the storage's
	// thread). Given as it starts, before anything is asked of it
	struct Done {
		std::function<void(uint32_t request_id, int shard, int32_t step, bool ok, std::vector<char> &&data)> read = {};
		std::function<void(uint32_t request_id, int shard, int32_t step)> written = {};
		std::function<void(int shard, int range, bool ok, std::vector<char> &&data)> range_read = {};
		std::function<void(int shard, int range)> range_written = {};
		// how the rows of the tables stage g reads are read of the model's files (the compute side's:
		// RealCompute::read_rows; none: it reads none), and where they go, read or not (from the storage's thread)
		std::function<bool(int g, int T, const std::vector<int32_t> &tokens, std::vector<char> &out, uint64_t &rows)> rows_of = {};
		std::function<void(uint32_t request_id, int g, int32_t step, bool ok, std::vector<char> &&data)> rows_read = {};
	};
	void start(Done d);
	static constexpr uint64_t slow_write_ns = 100000000;	// a checkpoint written this slowly, a line in the log

	std::set<int> shards() const;	// the shards it holds (from any thread)
	bool holds(int shard) const;	// ...
	void shard_read(int shard, int range, uint64_t offset, size_t bytes) override;
	void shard_write(int shard, int range, uint64_t offset, std::vector<char> &&data) override;
	void shard_stored(int shard) override;
	void rows_read(uint32_t request_id, int g, int32_t step, int T, std::vector<int32_t> &&tokens) override;
	bool checkpoint_put(uint32_t request_id, int shard, int32_t step, std::vector<char> &&data) override;
	bool checkpoint_room(size_t incoming, size_t bytes) const override;
	void checkpoint_read(uint32_t request_id, int shard, int32_t step, bool start) override;
	void checkpoint_drop(uint32_t request_id, int shard, int32_t step) override;
	void incarnation_put(uint32_t v) override;	// written in its turn; the next start takes v + 1

private:
	Done done;
	const size_t max_unwritten;
	std::string dir;
	mutable std::mutex mu;		// stores
	std::set<int> stores;
	bool set_stores(const std::set<int> &s);	// false: the file not written
	std::string checkpoint_path(uint32_t request_id, int shard, int32_t step) const;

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
