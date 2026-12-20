// Checkpoint replication (checkpoint_replication.cpp): a checkpoint's copies to the storage locations off its shard, sent by
// the shard's nodes, each to its share of them (CheckpointCopies::send). A request's things, as all of them are (request_delivery.h): each reads only what
// its methods are given, and sends, logs and counts nothing.
#pragma once
#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>

#include "protocol/completed_checkpoint.h"
#include "protocol/node/membership/node_context.h"
#include "protocol/node/kv_cache/kv_cache_state.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"
#include "protocol/node/delivery/transport.h"

namespace protocol {

// Checkpoint replication, as a node of the request's shard (CheckpointReplication; "Checkpoints": Where): its share of
// its checkpoints' copies to the storage locations off the shard (CheckpointCopies::send): the one whose copies go now,
// to which storage locations still, the farthest of which a whole copy has left this node, the copies on their
// way, the storage location last given one. Which step's checkpoint is taken is the KV cache's (KvCacheState::snapshot_checkpoint).
class CheckpointReplication {
public:
	// a copy in flight: of this step, to this storage location, begun then, or the last of it left or was asked then (kept here:
	// what is in flight is forgotten ask_after_ms after it left)
	struct Copy {
		int32_t step;
		int to;
		uint64_t t;
	};
	int32_t push() const { return push_; }		// the one whose copies go now, or went last (choose) ...
	const std::vector<int> &push_left() const { return push_left_; }	// ... to these storage locations still, in turn (none: its round is over)
	const std::vector<Copy> &copies() const { return copies_; }	// in the order begun
	// a copy of the checkpoint of step `step` is in flight
	bool copying(int32_t step) const;

	// The checkpoint whose copies go next (checkpoint_replication.cpp tells which; no_step: none), of its shard's this node
	// holds (held: the request's) of the steps the request keeps (kept); by this node's KV cache, how far the last stage is
	// (last_stage_progress) and the prompt's steps (M)
	int32_t next(const CheckpointRetention &kept, const KvCacheState &kv_cache, int32_t last_stage_progress, const StoredCheckpoints::OfRequest *held,
		     int32_t M, const NodeContext &node) const;
	// Checkpoint t (next's) is the one whose copies go now, to the storage locations `to` (this node's share of them,
	// CheckpointCopiesParts::share, which changes as the shard's nodes come and go) not given a copy of it yet, in turn from
	// the one after the storage location last given a copy; another than before begins its round. One of a step the
	// request no longer keeps goes to none.
	void choose(int32_t t, const CheckpointRetention &kept, std::vector<int> to)
	{
		if (t != no_step && t != push_) {
			push_ = t;
			given.clear();
		}
		push_left_.clear();
		if (push_ == no_step || !kept.retains(push_))
			return;
		std::sort(to.begin(), to.end());
		std::erase_if(to, [&](int x) { return given.count(x) > 0; });
		auto first = std::upper_bound(to.begin(), to.end(), push_turn);
		push_left_.insert(push_left_.end(), first, to.end());
		push_left_.insert(push_left_.end(), to.begin(), first);
	}

	// The copies in flight, of request req on shard `shard`, looked at by what the link up says of each (up) and
	// whether it waits for its read (stored): one ends once its last piece has left this node (the rest its taker asks
	// again, if missing, as of any), or nothing of it was asked for `failure_timeout` after the last of it left (its taker failed, or
	// keeping it no more), or the request no longer keeps its step. Those that end; and whether the link has room for
	// another (none that stays has pieces waiting here)
	struct Reviewed {
		std::vector<BulkId> ended;
		bool room = true;
	};
	Reviewed review(uint32_t req, int32_t shard, const CheckpointRetention &kept, uint64_t now, uint64_t failure_timeout, const Uplink &up,
			const StoredCheckpoints &stored);
	// a copy of the one chosen begins now, to the storage location next in its round, when the steps whose checkpoints' bytes this
	// node holds for its copies (held: given lately, Uplink::checkpoints_given, or being read for a copy) are fewer than
	// checkpoints_given_most or have it among them: that storage location; -1: none begins
	int copy_begins(uint64_t now, const std::set<int32_t> &held);
	// the request's checkpoints go out from the first
	void from_first();
	// this node leaves its shard: no copy is its any more
	void shard_left();
	void attempt_begins() { from_first(); }

private:
	int32_t push_ = no_step;
	std::vector<int> push_left_;
	std::set<int> given;	// the storage locations given a copy of the one chosen
	int32_t out = no_step;
	std::vector<Copy> copies_;
	int push_turn = -1;	// the storage location last given a copy: the next is the one after it
};

}	// namespace protocol
