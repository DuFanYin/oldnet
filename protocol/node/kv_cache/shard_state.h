// The request's state on the compute side, as this node has it (ShardState, shard_state.cpp; docs/protocol.md,
// "Catching up", "Checkpoints"). A request's things, as all of them are (node_request.h): each reads only what its
// methods are given, and sends, logs and counts nothing.
#pragma once
#include <algorithm>
#include <cstdint>

#include "protocol/common_checkpoint.h"
#include "protocol/node/kv_cache/value_wait.h"
#include "protocol/settings.h"

struct ProtocolTest;

namespace protocol {

// The request's state on the compute side, as this node has it (ShardState): whether it holds one, the last step done
// and the position after it, its version (a new one each time it is forgotten: what the compute side gives back of an
// older one is not taken); and catching up: the node took a whole state, and has not yet begun a step whose input it
// did not pull whole (docs/protocol.md, "Catching up").
class ShardState {
public:
	bool held() const { return held_; }
	int32_t done() const { return done_; }		// the last step done (-1: the empty state)
	int32_t n_past() const { return n_past_; }	// the position after it
	uint32_t version() const { return version_; }
	// catching up (catching_up, pushers.h): it took a state, and has not begun a step since whose input it did not
	// pull whole; caught_up: it has, and its record has not said so yet (the next record it tells its neighbours does)
	bool catching_up() const { return catching; }
	bool caught_up() const { return caught; }

	// usable: the node ready (`ready`), the state held, and not at a dead end
	bool usable(bool ready, const ValueWait &wait) const { return ready && held_ && !wait.stuck(); }

	void hold_empty() { held_ = true; }	// the empty state (what forget leaves)
	// forgotten: a new version of the state, which holds nothing
	void forget()
	{
		held_ = false;
		done_ = -1;
		n_past_ = 0;
		version_++;
	}
	// a whole state taken in its place (state transfer, a checkpoint), after step `step`, at position n_past
	void taken(int32_t step, int32_t n_past)
	{
		held_ = true;
		done_ = step;
		n_past_ = n_past;
	}
	// it begins to catch up (it took a state): true if it was not catching up already
	bool catch_up_begins();
	// step `step` done, the position after it n_past
	void step_done(int32_t step, int32_t n_past)
	{
		done_ = step;
		n_past_ = n_past;
	}
	// step i begins: caught up, if it was catching up, once its input came without a pull of it whole (an input pulled
	// whole shows that its push did not come, not that this node is behind: a cut from the pusher makes a node pull
	// every input whole, level with the others or ahead)
	void step_begins(int32_t i)
	{
		if (catching && pulled != i)
			caught = true;
	}
	// step i's input was pulled whole
	void pulled_whole(int32_t i) { pulled = std::max(pulled, i); }
	void catch_up_ends()
	{
		catching = caught = false;
		pulled = NO_STATE;
	}

	// The snapshot of it being taken by the compute side, for a checkpoint or for a whole state asked for: one at a time,
	// between two steps; the request goes on once it is in, or has come to nothing (the state went). Forgetting the state
	// does not end it: what the compute side gives back of it does.
	bool snapshot_pending() const { return snapshot_; }
	void snapshot_begins() { snapshot_ = true; }
	void snapshot_ends() { snapshot_ = false; }

	// Save: the step whose checkpoint the snapshot being taken is for (NO_STATE: none)
	int32_t saving() const { return saving_; }
	// The checkpoint is taken after step i (checkpoint_every, prompt_checkpoints; M: the prompt's steps, last: the
	// request's last step)
	static bool checkpoint_step(int32_t i, int32_t M, int32_t last, const Settings &set);
	// A step done: at a checkpoint step, its state usable and the step one the request keeps, the snapshot taken next
	// (between steps) is the checkpoint of it
	void save(int32_t step, const CheckpointsKept &kept, bool usable, int32_t M, int32_t last, const Settings &set);
	// the snapshot for it is in, or came to nothing
	void save_ends() { saving_ = NO_STATE; }

private:
	friend struct ::ProtocolTest;
	bool held_ = false;
	int32_t done_ = -1;
	int32_t n_past_ = 0;
	uint32_t version_ = 0;
	bool catching = false, caught = false;
	int32_t pulled = NO_STATE;	// the last step whose input it pulled whole
	bool snapshot_ = false;
	int32_t saving_ = NO_STATE;
};

}	// namespace protocol
