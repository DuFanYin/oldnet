// A node's storage (the device's storage, SimulationConfig::device), as the runtime's (runtime/node/disk_storage.h): the shards it holds; its checkpoints
// written; those put and not written yet, read from memory meanwhile and lost with the process; the writes in the
// order they came, the reads asked (before them); whether it is writing or reading one. A restart keeps the shards
// and what is written, and loses the rest (lose_unwritten); wiped, what is written goes too. It does what the
// protocol's NodeStorage asks (protocol/io.h), on the node's machine (machine.h).
#pragma once
#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <vector>

#include "simulator/cluster/machine.h"
#include "simulator/cluster/simulation_environment.h"

namespace simulator {

struct FakeStorage : protocol::NodeStorage {
	struct UnwrittenCheckpoint {
		std::vector<char> data;
		uint64_t t = 0, id = 0;
	};
	std::set<int> shards;
	std::map<CheckpointKey, std::pair<std::vector<char>, uint64_t>> flash;	// written: (bytes, when put)
	std::map<CheckpointKey, UnwrittenCheckpoint> unwritten;
	size_t unwritten_bytes = 0;
	std::deque<std::pair<CheckpointKey, uint64_t>> writes;	// a write (its put's id)
	std::deque<CheckpointKey> reads;
	bool busy = false;
	uint64_t puts = 0;	// numbers its puts: a write is of the put it was asked for, not of one put again since

	FakeStorage(SimulationEnvironment &w, Machine &m) : w(w), m(m) {}
	// a checkpoint put, to be written; refused (false) while others wait and it would take them past `most` bytes
	bool put(const CheckpointKey &k, std::vector<char> &&d, uint64_t t, size_t most);
	void drop(const CheckpointKey &k);	// gone at once, written or not
	// a write done: true when what it wrote is still the put it was asked for (not dropped, nor put again since)
	bool written(const CheckpointKey &k, uint64_t id);
	size_t lose_unwritten();	// the process goes: what was not written, and what it was asked

	// what the protocol asks (protocol/io.h, NodeStorage)
	bool checkpoint_put(uint32_t request_id, int shard, int32_t step, std::vector<char> &&d) override;
	bool checkpoint_room(size_t incoming, size_t bytes) const override;
	void checkpoint_read(uint32_t request_id, int shard, int32_t step) override;
	void checkpoint_drop(uint32_t request_id, int shard, int32_t step) override;
	void incarnation_put(uint32_t v) override;

private:
	SimulationEnvironment &w;
	Machine &m;
	void next();		// the storage's next read, or write
};

}	// namespace simulator
