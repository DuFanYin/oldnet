// The request's KV cache on the compute side, as this node has it (KvCacheState, kv_cache_state.cpp; docs/protocol.md,
// "Catching up", "Checkpoints"). A request's things, as all of them are (node_request.h): each reads only what its
// methods are given, and sends, logs and counts nothing.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>

#include "protocol/completed_checkpoint.h"
#include "protocol/node/kv_cache/value_wait.h"
#include "protocol/settings.h"

namespace protocol {

// The request's KV cache on the compute side, as this node has it (KvCacheState): whether it holds one, the last step done
// and the position after it, when it did its last steps, its version (a new one each time it is forgotten: what the
// compute side gives back of an older one is not taken); catching up: the node took a KV cache, and has not yet begun a
// step whose input it did not pull whole (docs/protocol.md, "Catching up"); and what it last said for pushing in its
// record, of this KV cache.
class KvCacheState {
public:
	bool held() const { return held_; }
	int32_t done() const { return done_; }		// the last step done (-1: the empty KV cache)
	int32_t n_past() const { return n_past_; }	// the position after it
	uint32_t version() const { return version_; }
	// catching up (catching_up, pushing_nodes.h): it took a KV cache, and has not begun a step since whose input it did not
	// pull whole; caught_up: it has, and its record has not said so yet (the next record it tells its neighbours does)
	bool catching_up() const { return catching; }
	bool caught_up() const { return caught; }
	// when step `step` was done, on this node's clock (0: not known: not one of its last kept_steps, or done before a KV
	// cache was taken)
	uint64_t done_at(int32_t step) const
	{
		const auto &[s, t] = done_times[(size_t)std::max(step, 0) % kept_steps];
		return step >= 0 && s == step ? t : 0;
	}
	// what this node last said for pushing in its record (RequestStatus::for_pushing), which pushing alone reads: kept
	// with the KV cache, and nothing once it is forgotten or replaced, as of a new one
	int32_t for_pushing() const { return for_pushing_; }
	void say_for_pushing(int32_t x) { for_pushing_ = x; }

	// can_progress: the node ready (`ready`), the KV cache held, and not at a lost value
	bool can_progress(bool ready, const ValueWait &wait) const { return ready && held_ && !wait.lost(); }

	void hold_empty_kv_cache() { held_ = true; }	// the empty KV cache (what forget leaves)
	// forgotten: a new version of the KV cache, which holds nothing
	void forget()
	{
		held_ = false;
		done_ = -1;
		n_past_ = 0;
		version_++;
		done_times.fill({ no_step, 0 });
		for_pushing_ = 0;
	}
	// a KV cache taken in its place (KV cache transfer, a checkpoint), after step `step`, at position n_past
	void taken(int32_t step, int32_t n_past)
	{
		held_ = true;
		done_ = step;
		n_past_ = n_past;
		done_times.fill({ no_step, 0 });
		for_pushing_ = 0;
	}
	// it begins to catch up (it took a KV cache): true if it was not catching up already
	bool catch_up_begins();
	// step `step` done at `now`, the position after it n_past
	void step_done(int32_t step, int32_t n_past, uint64_t now)
	{
		done_ = step;
		n_past_ = n_past;
		if (step >= 0)
			done_times[(size_t)step % kept_steps] = { step, now };
	}
	// step i begins: caught up, if it was catching up, once its input came without a pull of it whole (an input pulled
	// whole shows that its push did not come, not that this node is behind: a cut from the pushing node makes a node pull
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
		pulled = no_step;
	}

	// The snapshot of it being taken by the compute side, for a checkpoint or for a KV cache asked for: one at a time,
	// between two steps; the request goes on once it is in, or has come to nothing (the KV cache went). Forgetting the KV cache
	// does not end it: what the compute side gives back of it does.
	bool snapshot_pending() const { return snapshot_; }
	void snapshot_begins() { snapshot_ = true; }
	void snapshot_ends() { snapshot_ = false; }

	// Save: the step whose checkpoint the snapshot being taken is for (no_step: none)
	int32_t checkpoint_snapshot_step() const { return checkpoint_snapshot_step_; }
	// The checkpoint is taken after step i (checkpoint_every, prompt_checkpoints; M: the prompt's steps, last: the
	// request's last step)
	static bool checkpoint_step(int32_t i, int32_t M, int32_t last, const Settings &set);
	// A step done: at a checkpoint step, its KV cache able to progress and the step one the request keeps, the snapshot taken next
	// (between steps) is the checkpoint of it
	void snapshot_checkpoint(int32_t step, const CheckpointRetention &kept, bool can_progress, int32_t M, int32_t last, const Settings &set);
	// the snapshot for it is in, or came to nothing
	void checkpoint_snapshot_ends() { checkpoint_snapshot_step_ = no_step; }

private:
	bool held_ = false;
	int32_t done_ = -1;
	int32_t n_past_ = 0;
	uint32_t version_ = 0;
	bool catching = false, caught = false;
	int32_t pulled = no_step;	// the last step whose input it pulled whole
	// its last steps done and when (a node a step or more ahead of another's told step is not late on it)
	static constexpr size_t kept_steps = 4;
	std::array<std::pair<int32_t, uint64_t>, kept_steps> done_times{ { { no_step, 0 }, { no_step, 0 }, { no_step, 0 }, { no_step, 0 } } };
	int32_t for_pushing_ = 0;
	bool snapshot_ = false;
	int32_t checkpoint_snapshot_step_ = no_step;
};

}	// namespace protocol
