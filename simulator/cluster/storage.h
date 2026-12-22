// A node's storage, as the runtime's (runtime/node/disk_storage.h): the shards it holds; checkpoints written, and those
// put and not written yet (read from memory meanwhile, lost with the process); a shard's ranges read for the nodes that
// pull them and written as they are pulled (their time taken, their bytes not kept: the stand-in model has none). Every
// read and write is a request in the device's storage's queue (Machine::storage_ask, device/storage.h), of the tier of
// what waits for it. What the process holds of it changes at once; what outlives it (a checkpoint, the shards held, a
// delete, the incarnation), once written. A restart keeps the shards and what is written; a wipe loses what is written
// too.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "simulator/cluster/machine.h"

namespace simulator {

struct FakeStorage : protocol::NodeStorage {
	struct Unwritten {
		std::vector<char> data;
		uint64_t t = 0, id = 0;		// when put, and its put's number
		uint64_t write = 0;		// its write's request
	};
	std::set<int> shards;					// held, as the process has them
	std::set<int> shards_unwritten;				// ... of them, those the storage has not written are held
	std::map<protocol::CheckpointId, std::pair<std::vector<char>, uint64_t>> flash;	// written: bytes, when put
	std::map<protocol::CheckpointId, Unwritten> unwritten;
	std::set<protocol::CheckpointId> dropping;		// written, and dropped by the process: deleted in the storage's turn
	size_t unwritten_bytes = 0;
	std::map<protocol::CheckpointId, uint64_t> reading;		// being read: its request
	int written_shard = -1;		// the shard a range of which it wrote last, pulled (-1: none), and when: a shard
	uint64_t written_at = 0;	// coming to the node (the oracle's)
	uint64_t puts = 0;

	FakeStorage(World &w, Machine &m) : w(w), m(m) {}
	size_t lose_unwritten();	// the process goes: what was not written, and what it asked of the storage

	bool checkpoint_put(const protocol::CheckpointId &k, std::vector<char> &&d) override;
	bool checkpoint_room(size_t incoming, size_t bytes) const override;
	void checkpoint_read(const protocol::CheckpointId &k, bool start) override;
	void checkpoint_drop(const protocol::CheckpointId &k) override;
	void incarnation_put(uint32_t v) override;
	void shard_read(int shard, int range, uint64_t offset, size_t bytes) override;
	void shard_write(int shard, int range, uint64_t offset, std::vector<char> &&data) override;
	void shard_stored(int shard) override;
	void rows_read(uint32_t run_no, int g, int32_t step, int T, std::vector<int32_t> &&tokens) override;

private:
	World &w;
	Machine &m;
	void read_done(const protocol::CheckpointId &k, bool ok, std::vector<char> &&data);
};

}	// namespace simulator
