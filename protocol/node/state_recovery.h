// A request's state across faults, at this node (docs/protocol.md, "Checkpoints", and state transfer): what this node
// saves and gives of it, so that a node without a usable state can get one, and how it gets one itself. A snapshot the
// compute side takes (PendingSnapshot) is a checkpoint (Checkpointing) or a whole state for the nodes of the shard that
// asked for it (StateTransfer, the giver's side); a node without a usable state takes the farthest it can get
// (StateRecovery). The checkpoints its storage holds are the node's (StoredCheckpoints), and the common checkpoint the
// client's and the node's alike (CommonCheckpoint); the core puts them all to work (node_states.cpp).
// A request's things, as all of them are (node_request.h): each reads only what its methods are given, and sends, logs and
// counts nothing.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "protocol/common_checkpoint.h"
#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/node/node_facts.h"
#include "protocol/node/step_computation.h"
#include "protocol/node/stored_checkpoints.h"
#include "protocol/node/value_wait.h"
#include "protocol/settings.h"

struct ProtocolTest;

namespace protocol {

// The snapshot being taken by the compute side (PendingSnapshot): one at a time, between two steps, for a checkpoint
// or for a whole state asked for; the request goes on once it is in.
class PendingSnapshot {
public:
	bool pending() const { return pending_; }
	void begins() { pending_ = true; }
	// in, or come to nothing (the state went)
	void ends() { pending_ = false; }

private:
	bool pending_ = false;
};

// Checkpointing, as a node of the request's shard (Checkpointing; "Checkpoints": The checkpoint, Take and keep): the
// step whose checkpoint the snapshot being taken is for; and, this node its shard's pusher, its checkpoints' copies to
// the storers off the shard (Pushing::push_copies): the one whose copies go now, to which storers still, the farthest
// of which a whole copy has left this node, the copies on their way, the storer last given one.
class Checkpointing {
public:
	// a copy on its way: of this step, to this storer, begun then, or the last of it left or was asked then (kept here:
	// what is on its way is forgotten ask_after_ms after it left)
	struct Copy {
		int32_t step;
		int to;
		uint64_t t;
	};
	int32_t taking() const { return taking_; }	// NO_STATE: none
	int32_t push() const { return push_; }		// the one whose copies go now, or went last (choose) ...
	const std::vector<int> &push_left() const { return push_left_; }	// ... to these storers still, in turn (none: its round is over)
	int32_t out() const { return out_; }		// the farthest of which a whole copy has left this node, in this attempt
	const std::vector<Copy> &copies() const { return copies_; }	// in the order begun
	// a copy of the checkpoint of step `step` is on its way
	bool copying(int32_t step) const;

	// The checkpoint is taken after step i (checkpoint_every, prompt_checkpoints; M: the prompt's steps, last: the
	// request's last step)
	static bool checkpoint_step(int32_t i, int32_t M, int32_t last, const Settings &set);
	// The checkpoint whose copies go next (state_recovery.cpp tells which; NO_STATE: none), of its shard's this node
	// holds (held: the request's) not older than the drop line; by this node's state, how far the last stage is (top),
	// the common checkpoint, the prompt's steps (M) and the attempt
	int32_t next(int32_t line, const ShardState &state, int32_t top, const CommonCheckpoint &common,
		     const StoredCheckpoints::Held *held, int32_t M, uint64_t attempt, const NodeFacts &node) const;
	// Checkpoint t (next's) is the one whose copies go now: another than before begins its round, to the storers `to`
	// gives (those this node pushes it to: asked only then), in turn from the one after the storer last given a copy; it
	// goes on while it stays chosen. One older than the drop line goes to none.
	template <class To> void choose(int32_t t, int32_t line, To &&to)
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
		if (push_ != NO_STATE && push_ < line)
			push_left_.clear();
	}

	// A step done: at a checkpoint step, its state usable and the step not older than the drop line, the snapshot taken
	// next (between steps) is the checkpoint of it
	void take(int32_t step, int32_t line, bool usable, int32_t M, int32_t last, const Settings &set);
	// the snapshot is in, or came to nothing
	void snapshot_ends() { taking_ = NO_STATE; }
	// The copies on their way, of request req on shard `shard`, looked at by what the link up says of each (up) and
	// whether it waits for its read (stored): one ends once its last piece has left this node (the rest its taker asks
	// again, if lost, as of any), or nothing of it was asked for `gone` after the last of it left (its taker gone, or
	// keeping it no more), or it is older than the drop line. Those that end; and whether the link has room for another
	// (none that stays has pieces waiting here)
	struct Reviewed {
		std::vector<BulkId> ended;
		bool room = true;
	};
	Reviewed review(uint32_t req, int32_t shard, int32_t line, uint64_t now, uint64_t gone, const Uplink &up,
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
	int32_t taking_ = NO_STATE;
	int32_t push_ = NO_STATE;
	std::vector<int> push_left_;
	int32_t out_ = NO_STATE;
	std::vector<Copy> copies_;
	int push_turn = -1;	// the storer last given a copy: the next is the one after it
};

// State transfer at the giver (StateTransfer): who asked for the whole state, and through which node; to whom it gave
// which copy.
class StateTransfer {
public:
	// who asked for it, and through which node (-1: directly)
	const std::map<int, int> &asked_by() const { return asked_by_; }
	// to whom it gave its state, which copy (Z(q, step), ValueName::copy: on its way while given_coming says so)
	const std::map<int, ValueName> &given() const { return given_; }
	const ValueName *given_to(int x) const
	{
		auto g = given_.find(x);
		return g == given_.end() ? nullptr : &g->second;
	}

	void asked(int x, int through) { asked_by_[x] = through; }
	void gave(int x, const ValueName &n) { given_[x] = n; }
	// those who asked are given it now, or nobody is (the snapshot came to nothing)
	void asks_end() { asked_by_.clear(); }
	// a state given in the attempt before is of no use (On its way)
	void attempt_begins() { given_.clear(); }

private:
	std::map<int, int> asked_by_;
	std::map<int, ValueName> given_;
};

// Where the request's state comes from when this node has no usable one (StateRecovery; "Checkpoints": Get; and state
// transfer, at the taker): the holders of its shard's checkpoints its client told it, the checkpoints found at a dead
// end; its asks of the nodes of its shard for their whole state (when it last asked, how long it waits to ask again,
// the nodes asked), and the one a node said is on its way.
class StateRecovery {
public:
	// Tell the holders: the holders of this shard's checkpoints its client told it, by step (from the latest poll that
	// told any, of this attempt)
	const std::map<int32_t, std::vector<int>> &told() const { return told_; }
	// x is one of them, of the checkpoint at `step`
	bool told_holder(int32_t step, int x) const;
	// Get: the steps of this shard's checkpoints found at a dead end in this attempt, with the holders that said they
	// have not: not taken again until another holder is known
	const std::map<int32_t, std::set<int>> &dead() const { return dead_; }
	// asking for a whole state: when it last asked, how long it waits to ask again (twice as long each time, up to a
	// poll period), and the nodes of its shard asked (one more each time: one copy comes, not one from each)
	uint64_t t_asked() const { return t_asked_; }
	uint64_t gap() const { return gap_; }
	const std::set<int> &tried() const { return tried_; }
	// a node said a state is on its way to this one: which node (-1: none), of which step, until when (it will have
	// left that node's link up, and quiet_ms after)
	int coming_from() const { return from; }
	int32_t coming_step() const { return step; }
	uint64_t coming_until() const { return until; }

	// Get: where this node takes the request's state from (NodeRequest::best_source, which reads this and the rest of
	// the request): its own checkpoint (the empty state among them), or one it pulls (NO_STATE: none)
	struct Source {
		int32_t step = NO_STATE;
		bool own = false;
	};
	// The checkpoint of this shard at `step` was found at a dead end, and no holder is known that has not said it has not
	bool dead_checkpoint(int32_t step, const NodeFacts &node) const;
	// The holders: whom checkpoint n is pulled from
	std::vector<int> holders(const ValueName &n, const NodeFacts &node) const;

	// a new attempt: nothing told of the holders, nor found at a dead end, in it; a state asked for starts over
	void attempt_begins();
	// a poll told these holders, (step, node), of the N nodes
	void holders_told(const std::vector<std::pair<int32_t, int>> &holders, int N);
	// this shard's checkpoint at `step` is at a dead end: remembered with the holders that said they have not (m)
	void dead_found(int32_t step, const MissingValue *m);
	// its state usable: it asks no more; the next ask starts over
	void asks_end()
	{
		gap_ = 0;
		tried_.clear();
	}
	// it asks now (one more of its shard: tries)
	void asked(uint64_t now, const Settings &set);
	void tries(int x) { tried_.insert(x); }
	// node x said its state after step `step` is on its way, until then
	void on_its_way(int x, int32_t step, uint64_t until);
	// no state is on its way to this node, nor asked for: the next ask starts over
	void transfer_ends();

private:
	friend struct ::ProtocolTest;
	std::map<int32_t, std::vector<int>> told_;
	std::map<int32_t, std::set<int>> dead_;
	uint64_t t_asked_ = 0, gap_ = 0;
	std::set<int> tried_;
	int from = -1;
	int32_t step = NO_STATE;
	uint64_t until = 0;
};

}	// namespace protocol
