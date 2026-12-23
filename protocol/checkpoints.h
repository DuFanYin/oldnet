// The checkpoints in a node's storage, which outlive its process: those written, and those put and not yet written. A
// checkpoint is of a lane's admission (CheckpointId); what request that is, and whether the checkpoint is still for
// something, is whoever is told the lanes' to say (retain's keep). It counts its changes, so that what is made of which
// checkpoints are there is made again when they are other, and only then.
#pragma once
#include <cstdint>
#include <set>
#include <vector>

#include "protocol/io.h"
#include "protocol/names.h"

namespace protocol {

class Checkpoints {
public:
	const std::set<CheckpointId> &written() const { return written_; }
	const std::set<CheckpointId> &putting() const { return putting_; }	// put, not yet written
	bool holds(const CheckpointId &c) const { return written_.count(c) > 0; }
	bool puts(const CheckpointId &c) const { return putting_.count(c) > 0; }
	uint64_t changes() const { return changes_; }

	// the storage held these as the process started
	void found(const std::vector<StoredCheckpoint> &stored)
	{
		for (const StoredCheckpoint &c : stored)
			written_.insert(c.id);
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
	// one written could not be read: the storage does not hold it after all
	void unreadable(const CheckpointId &c)
	{
		written_.erase(c);
		changes_++;
	}
	// those written that keep(c) does not say to keep are dropped
	template <class Keep> void retain(Keep keep, NodeStorage &store)
	{
		for (auto it = written_.begin(); it != written_.end();)
			if (keep(*it))
				++it;
			else {
				store.checkpoint_drop(*it);
				it = written_.erase(it);
				changes_++;
			}
	}

private:
	std::set<CheckpointId> written_, putting_;
	uint64_t changes_ = 0;
};

}	// namespace protocol
