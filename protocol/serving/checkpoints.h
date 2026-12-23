// The checkpoints in a node's storage. They outlive its process, and each is of a lane's admission (CheckpointId): of a
// request's run. So a run has them (Checkpoints): those written and those put and not yet written, each dropped once it
// is for nothing, and all of them as the run ends. Those the storage held as the process started are of no run of this
// process yet (CheckpointsFound): each goes to the run of its admission as that begins, and is dropped once its lane is
// told that admission is over.
#pragma once
#include <cstdint>
#include <set>
#include <vector>

#include "protocol/io/storage.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"

namespace protocol {

// The checkpoints a node holds in memory at most, of `most` bytes at most, as its budget counts it (Node::held_most):
// those waiting to be written (within the storage's cap, checkpoints_unwritten_max); and of each lane the snapshot it
// packs of its KV cache, the one it takes, coming in pieces and then restored, and the copy of another shard's it asked
// for, coming in pieces and then put to its storage
inline uint64_t checkpoints_held_most(const Layout &layout, const Terms &t, uint64_t most)
{
	return checkpoints_unwritten_max(t.lanes, layout.store, most) + 3 * (uint64_t)t.lanes * most;
}

// A run's checkpoints in the storage. It is the one list of them: what the storage is told and what the list says change
// together, here. It counts its changes, so that what is made of which checkpoints are there is made again when they
// are other, and only then
class Checkpoints {
public:
	Checkpoints(int32_t lane, const Admission &admission) : lane_(lane), admission_(admission) {}
	CheckpointId id(int32_t shard, int32_t step) const { return CheckpointId{ lane_, admission_, shard, step }; }
	const std::set<CheckpointId> &written() const { return written_; }
	const std::set<CheckpointId> &putting() const { return putting_; }	// put, not yet written
	bool holds(int32_t shard, int32_t step) const { return written_.count(id(shard, step)) > 0; }
	bool puts(int32_t shard, int32_t step) const { return putting_.count(id(shard, step)) > 0; }
	uint64_t changes() const { return changes_; }

	// the storage held it as the process started
	void found(const CheckpointId &c)
	{
		written_.insert(c);
		changes_++;
	}
	// a checkpoint is put to the storage, if it takes it (NodeStorage::checkpoint_put)
	void put(const CheckpointId &c, std::vector<char> &&bytes, NodeStorage &store)
	{
		if (store.checkpoint_put(c, std::move(bytes))) {
			putting_.insert(c);
			changes_++;
		}
	}
	// ... is written
	void wrote(const CheckpointId &c)
	{
		putting_.erase(c);
		written_.insert(c);
		changes_++;
	}
	// one written could not be read: it is no checkpoint, and the storage is to hold it no more
	void unreadable(const CheckpointId &c, NodeStorage &store)
	{
		if (written_.erase(c))
			store.checkpoint_drop(c);
		changes_++;
	}
	// those written before the completed one are for nothing, but the attempt's start
	void keep(int32_t completed, int32_t start, NodeStorage &store)
	{
		for (auto it = written_.begin(); it != written_.end();)
			if (it->step >= completed || it->step == start)
				++it;
			else {
				store.checkpoint_drop(*it);
				it = written_.erase(it);
				changes_++;
			}
	}
	// the run ends: none is for anything (one put and not yet written is dropped as it is: the storage tells of it no more)
	void drop(NodeStorage &store)
	{
		for (const std::set<CheckpointId> *of : { &written_, &putting_ })
			for (const CheckpointId &c : *of)
				store.checkpoint_drop(c);
		written_.clear();
		putting_.clear();
		changes_++;
	}

private:
	const int32_t lane_;
	const Admission admission_;
	std::set<CheckpointId> written_, putting_;
	uint64_t changes_ = 0;
};

// The checkpoints the storage held as the process started, of an admission this process has had no run of. Whether one is
// still for something is the lanes' to be told: of its admission with the request in it, it is that run's from then; of a
// later admission, or of its request done, it is dropped; told of neither it stays (a node of before this process may have been
// told more than this one yet)
class CheckpointsFound {
public:
	// (one of no lane the node has is of nothing)
	void found(const std::vector<StoredCheckpoint> &stored, int lanes, NodeStorage &store)
	{
		for (const StoredCheckpoint &c : stored)
			if (c.id.lane >= 0 && c.id.lane < lanes)
				ids_.insert(c.id);
			else
				store.checkpoint_drop(c.id);
	}
	// the lane is told t; run: its run's checkpoints, with a run of that admission
	void told(int32_t lane, const Told &t, Checkpoints *run, NodeStorage &store)
	{
		for (auto it = ids_.lower_bound(CheckpointId{ lane, Admission{}, -1, -1 }); it != ids_.end() && it->lane == lane;) {
			if (it->admission > t.admission) {
				++it;
				continue;
			}
			if (run && it->admission == t.admission)
				run->found(*it);
			else
				store.checkpoint_drop(*it);
			it = ids_.erase(it);
		}
	}

private:
	std::set<CheckpointId> ids_;
};

}	// namespace protocol
