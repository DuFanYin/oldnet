// A request's state across faults, at this node (docs/protocol.md, "Checkpoints", and state transfer): what this node
// saves and gives of it, so that a node without a usable state can get one, and how it gets one itself. A snapshot the
// compute side takes (ShardState::snapshot_pending) is a checkpoint (Checkpointing) or a whole state for the nodes of the shard that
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

// State transfer (StateTransfer): a whole state given from one node of a shard to another, both sides of it, getting
// there's. At the giver: who asked for the whole state, and through which node; to whom it gave which copy. At the
// taker: when it last asked, how long it waits to ask again (twice as long each time, up to a poll period), and the
// nodes of its shard asked (one more each time: one copy comes, not one from each); and the one a node said is on its
// way. Which state the taker takes is the request's (NodeRequest::takes_state, StateRecovery::state_source).
class StateTransfer {
public:
	// The giver: who asked for it, and through which node (-1: directly)
	const std::map<int, int> &asked_by() const { return asked_by_; }
	// to whom it gave its state, which copy (Z(q, step), ValueName::copy: on its way while given_coming says so)
	const std::map<int, ValueName> &given() const { return given_; }
	const ValueName *given_to(int x) const
	{
		auto g = given_.find(x);
		return g == given_.end() ? nullptr : &g->second;
	}
	// The taker: when it last asked, how long it waits to ask again, and the nodes of its shard asked
	uint64_t t_asked() const { return t_asked_; }
	uint64_t gap() const { return gap_; }
	const std::set<int> &tried() const { return tried_; }
	// a node said a state is on its way to this one: which node (-1: none), of which step, until when (it will have
	// left that node's link up, and quiet_ms after)
	int coming_from() const { return from; }
	int32_t coming_step() const { return step; }
	uint64_t coming_until() const { return until; }

	// The giver: x asked for it through `through`; x was given copy n; those who asked are given it now, or nobody is
	// (the snapshot came to nothing)
	void asked(int x, int through) { asked_by_[x] = through; }
	void gave(int x, const ValueName &n) { given_[x] = n; }
	void asks_end() { asked_by_.clear(); }
	// The taker: its state usable, it asks no more (the next ask starts over); it asks now (one more of its shard:
	// tries); node x said its state after step `step` is on its way, until then; no state is on its way to it, nor asked
	// for: the next ask starts over
	void asking_ends()
	{
		gap_ = 0;
		tried_.clear();
	}
	void asks(uint64_t now, const Settings &set);
	void tries(int x) { tried_.insert(x); }
	void on_its_way(int x, int32_t step, uint64_t until);
	void transfer_ends();
	// a new attempt: a state given in the attempt before is of no use (On its way), and one asked for starts over
	void attempt_begins()
	{
		given_.clear();
		transfer_ends();
	}

private:
	friend struct ::ProtocolTest;
	std::map<int, int> asked_by_;
	std::map<int, ValueName> given_;
	uint64_t t_asked_ = 0, gap_ = 0;
	std::set<int> tried_;
	int from = -1;
	int32_t step = NO_STATE;
	uint64_t until = 0;
};

// Where this node takes the request's state from (a state source): its own checkpoint, read from its own storage (the
// empty state among them: every node has it); a checkpoint of its shard pulled from a holder; or the state a node of
// its shard holds in memory, given whole (state transfer). NONE: none (step NO_STATE)
struct StateSource {
	enum Kind : uint8_t { NONE, OWN_CHECKPOINT, PULLED_CHECKPOINT, STATE_TRANSFER };
	int32_t step = NO_STATE;
	Kind kind = NONE;
};

// Where the request's state comes from (StateRecovery; "Checkpoints": Get): the holders of its shard's checkpoints its
// client told it, and the checkpoints found at a dead end (every holder there said it has not); what the hold rule
// (hold_rule.h) last concluded, asked by the core (Node::conclude_recovery): whether its shard must start over and its
// start state, the state source, and the outputs of its stage it has not that are needed (outputs to pull: the model's
// PullOutput); and the outputs of its stage every node there said it has not (outputs held by none: the evidence that
// they must be made again). Asking the nodes of its shard for a whole state is getting there's (StateTransfer).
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

	// Get: the state source (StateSource); whether its shard must start over; the start state of the earliest step its
	// shard must make (NO_STATE: it must make none); the outputs to pull and those held by none, by step
	const StateSource &state_source() const { return state_source_; }
	bool must_start_over() const { return must_start_over_; }
	int32_t start_state() const { return start_state_; }
	const std::vector<int32_t> &outputs_to_pull() const { return outputs_to_pull_; }
	const std::set<int32_t> &outputs_held_by_none() const { return outputs_held_by_none_; }
	// The checkpoint of this shard at `step` was found at a dead end, and no holder is known that has not said it has not
	bool dead_checkpoint(int32_t step, const NodeFacts &node) const;
	// The holders: whom checkpoint n is pulled from
	std::vector<int> holders(const ValueName &n, const NodeFacts &node) const;

	// a new attempt: nothing told of the holders, nor found at a dead end, in it
	void attempt_begins();
	// what the hold rule concluded now (Node::conclude_recovery)
	void concluded(const StateSource &state_source, bool must_start_over, int32_t start_state,
		       std::vector<int32_t> &&outputs_to_pull)
	{
		state_source_ = state_source;
		must_start_over_ = must_start_over;
		start_state_ = start_state;
		outputs_to_pull_ = std::move(outputs_to_pull);
	}
	// every node there said it has not its stage's output of `step`; a node holds it again
	void output_found_held_by_none(int32_t step) { outputs_held_by_none_.insert(step); }
	void output_held_again(int32_t step) { outputs_held_by_none_.erase(step); }
	// this node leaves its shard: what it knew of where the shard's state is goes
	void shard_left();
	// a poll told these holders, (step, node), of the N nodes
	void holders_told(const std::vector<std::pair<int32_t, int>> &holders, int N);
	// this shard's checkpoint at `step` is at a dead end: remembered with the holders that said they have not (m)
	void dead_found(int32_t step, const MissingValue *m);

private:
	friend struct ::ProtocolTest;
	std::map<int32_t, std::vector<int>> told_;
	std::map<int32_t, std::set<int>> dead_;
	StateSource state_source_;
	bool must_start_over_ = false;
	int32_t start_state_ = NO_STATE;
	std::vector<int32_t> outputs_to_pull_;
	std::set<int32_t> outputs_held_by_none_;
};

}	// namespace protocol
