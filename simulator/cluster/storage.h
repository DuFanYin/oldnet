// A node's storage, as the runtime's (runtime/node/disk_storage.h): the shards it holds; checkpoints written, and those
// put and not written yet (read from memory meanwhile, lost with the process); one read or write at a time on the
// device's storage, reads first. A restart keeps the shards and what is written; a wipe loses what is written too.
#pragma once
#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <vector>

#include "simulator/cluster/machine.h"

namespace simulator {

struct FakeStorage : protocol::NodeStorage {
	struct Unwritten {
		std::vector<char> data;
		uint64_t t = 0, id = 0;
	};
	std::set<int> shards;
	std::map<CheckpointKey, std::pair<std::vector<char>, uint64_t>> flash;	// written: bytes, when put
	std::map<CheckpointKey, Unwritten> unwritten;
	size_t unwritten_bytes = 0;
	std::deque<std::pair<CheckpointKey, uint64_t>> writes;	// a write, of its put's id
	std::deque<CheckpointKey> reads;
	bool busy = false;
	uint64_t puts = 0;

	FakeStorage(World &w, Machine &m) : w(w), m(m) {}
	size_t lose_unwritten();	// the process goes: what was not written, and what it was asked

	bool checkpoint_put(uint32_t request_id, int shard, int32_t step, std::vector<char> &&d) override;
	bool checkpoint_room(size_t incoming, size_t bytes) const override;
	void checkpoint_read(uint32_t request_id, int shard, int32_t step) override;
	void checkpoint_drop(uint32_t request_id, int shard, int32_t step) override;
	void incarnation_put(uint32_t v) override;

private:
	World &w;
	Machine &m;
	bool put(const CheckpointKey &k, std::vector<char> &&d, uint64_t t, size_t most);
	bool written(const CheckpointKey &k, uint64_t id);
	void read_done(const CheckpointKey &k, bool ok, std::vector<char> &&data);
	void next();
};

}	// namespace simulator
