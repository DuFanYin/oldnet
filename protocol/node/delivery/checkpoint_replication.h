// Checkpoint replication (checkpoint_replication.cpp): a checkpoint's copies to the storers off its shard, sent by the
// shard's pusher (Pushing::push_copies). A request's things, as all of them are (node_request.h): each reads only what
// its methods are given, and sends, logs and counts nothing.
#pragma once
#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>

#include "protocol/common_checkpoint.h"
#include "protocol/node/membership/node_facts.h"
#include "protocol/node/kv_cache/shard_state.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"
#include "protocol/node/delivery/transport.h"

struct ProtocolTest;

namespace protocol {

// Checkpoint replication, as a node of the request's shard (CheckpointReplication; "Checkpoints": Take and keep): this
// node its shard's pusher, its checkpoints' copies to the storers off the shard (Pushing::push_copies): the one whose
// copies go now, to which storers still, the farthest of which a whole copy has left this node, the copies on their
// way, the storer last given one. Which step's checkpoint is taken is the state's (ShardState::save).
class CheckpointReplication {
public:
	// a copy on its way: of this step, to this storer, begun then, or the last of it left or was asked then (kept here:
	// what is on its way is forgotten ask_after_ms after it left)
	struct Copy {
		int32_t step;
		int to;
		uint64_t t;
	};
	int32_t push() const { return push_; }		// the one whose copies go now, or went last (choose) ...
	const std::vector<int> &push_left() const { return push_left_; }	// ... to these storers still, in turn (none: its round is over)
	int32_t out() const { return out_; }		// the farthest of which a whole copy has left this node, in this attempt
	const std::vector<Copy> &copies() const { return copies_; }	// in the order begun
	// a copy of the checkpoint of step `step` is on its way
	bool copying(int32_t step) const;

	// The checkpoint whose copies go next (checkpoint_replication.cpp tells which; NO_STATE: none), of its shard's this node
	// holds (held: the request's) of the steps the request keeps (kept); by this node's state, how far the last stage is
	// (top) and the prompt's steps (M)
	int32_t next(const CheckpointsKept &kept, const ShardState &state, int32_t top, const StoredCheckpoints::Held *held,
		     int32_t M, const NodeFacts &node) const;
	// Checkpoint t (next's) is the one whose copies go now: another than before begins its round, to the storers `to`
	// gives (those this node pushes it to: asked only then), in turn from the one after the storer last given a copy; it
	// goes on while it stays chosen. One of a step the request no longer keeps goes to none.
	template <class To> void choose(int32_t t, const CheckpointsKept &kept, To &&to)
	{
		if (t != NO_STATE && t != push_) {
			push_ = t;
			push_left_.clear();
			std::vector<int> v = to();
			std::sort(v.begin(), v.end());
			auto first = std::upper_bound(v.begin(), v.end(), push_turn);
			push_left_.insert(push_left_.end(), first, v.end());
			push_left_.insert(push_left_.end(), v.begin(), first);
		}
		if (push_ != NO_STATE && !kept.keeps(push_))
			push_left_.clear();
	}

	// The copies on their way, of request req on shard `shard`, looked at by what the link up says of each (up) and
	// whether it waits for its read (stored): one ends once its last piece has left this node (the rest its taker asks
	// again, if lost, as of any), or nothing of it was asked for `gone` after the last of it left (its taker gone, or
	// keeping it no more), or the request no longer keeps its step. Those that end; and whether the link has room for
	// another (none that stays has pieces waiting here)
	struct Reviewed {
		std::vector<BulkId> ended;
		bool room = true;
	};
	Reviewed review(uint32_t req, int32_t shard, const CheckpointsKept &kept, uint64_t now, uint64_t gone, const Uplink &up,
			const StoredCheckpoints &stored);
	// a copy of the one chosen begins now, to the storer next in its round, when the steps whose checkpoints' bytes this
	// node holds for its copies (held: given lately, Uplink::checkpoints_given, or being read for a copy) are fewer than
	// CHECKPOINTS_GIVEN_MOST or have it among them: that storer; -1: none begins
	int copy_begins(uint64_t now, const std::set<int32_t> &held);
	// the request's checkpoints go out from the first
	void from_first();
	// this node leaves its shard, and is no longer its pusher: no copy is its any more
	void shard_left();
	void attempt_begins() { from_first(); }

private:
	friend struct ::ProtocolTest;
	int32_t push_ = NO_STATE;
	std::vector<int> push_left_;
	int32_t out_ = NO_STATE;
	std::vector<Copy> copies_;
	int push_turn = -1;	// the storer last given a copy: the next is the one after it
};

}	// namespace protocol
