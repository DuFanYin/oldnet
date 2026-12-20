// The request's KV cache on the compute side, as this node has it (KvCacheState, kv_cache_state.cpp; docs/protocol.md,
// "Catching up", "Checkpoints"). A request's things, as all of them are (request_delivery.h): each reads only what its
// methods are given, and sends, logs and counts nothing.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <utility>

#include "protocol/completed_checkpoint.h"
#include "protocol/settings.h"

namespace protocol {

// The request's KV cache on the compute side, as this node has it (KvCacheState): whether it holds one, the last step done
// and the position after it, how long the compute side took on its last steps and when it last went on (a step done, or
// taken), its version (a new one each time it is forgotten: what the compute side gives back of an older one is not
// taken). Whether it is catching up, and what it said for pushing, are delivery's (RequestDelivery).
class KvCacheState {
public:
	bool held() const { return held_; }
	int32_t done() const { return done_; }		// the last step done (-1: the empty KV cache)
	int32_t n_past() const { return n_past_; }	// the position after it
	uint32_t version() const { return version_; }
	// how long the compute side took on step `step`, its waits for the all-reduces taken off (StepComputation::computed;
	// none: not one of its last kept_steps, or done before a KV cache was taken)
	std::optional<uint64_t> took(int32_t step) const
	{
		const auto &[s, t] = step_times[(size_t)std::max(step, 0) % kept_steps];
		return step >= 0 && s == step ? std::optional<uint64_t>(t) : std::nullopt;
	}
	// when it last went on: its last step done, or it was taken (0: none held)
	uint64_t went_on_at() const { return went_on_; }

	// the empty KV cache (what forget leaves), held from now
	void hold_empty_kv_cache(uint64_t now)
	{
		held_ = true;
		went_on_ = now;
	}
	// forgotten: a new version of the KV cache, which holds nothing
	void forget()
	{
		held_ = false;
		done_ = -1;
		n_past_ = 0;
		version_++;
		step_times.fill({ no_step, 0 });
		went_on_ = 0;
	}
	// a KV cache taken in its place (KV cache transfer, a checkpoint), after step `step`, at position n_past, now
	void taken(int32_t step, int32_t n_past, uint64_t now)
	{
		held_ = true;
		done_ = step;
		n_past_ = n_past;
		step_times.fill({ no_step, 0 });
		went_on_ = now;
	}
	// step `step` done at `now`, the position after it n_past, the compute side's time on it `took`
	void step_done(int32_t step, int32_t n_past, uint64_t now, uint64_t took)
	{
		done_ = step;
		n_past_ = n_past;
		if (step >= 0)
			step_times[(size_t)step % kept_steps] = { step, took };
		went_on_ = now;
	}

	// The snapshot of it being taken by the compute side, for a checkpoint or for a KV cache asked for: one at a time,
	// between two steps; the request goes on once it is in, or has come to nothing (the KV cache went). Forgetting the KV cache
	// does not end it: what the compute side gives back of it does.
	bool snapshot_pending() const { return snapshot; }
	void snapshot_begins() { snapshot = true; }
	void snapshot_ends() { snapshot = false; }

	// Save: the step whose checkpoint the snapshot being taken is for (no_step: none)
	int32_t checkpoint_snapshot_step() const { return checkpoint_snapshot_step_; }
	// the snapshot taken next (between steps) is the checkpoint of step `step` (which step: the KV cache chain's, as the
	// scheduling's policy has it: KvCacheChain::snapshot_after)
	void snapshot_checkpoint(int32_t step) { checkpoint_snapshot_step_ = step; }
	// the snapshot for it is in, or came to nothing
	void checkpoint_snapshot_ends() { checkpoint_snapshot_step_ = no_step; }

private:
	bool held_ = false;
	int32_t done_ = -1;
	int32_t n_past_ = 0;
	uint32_t version_ = 0;
	// its last steps done and the compute side's time on each (a node a step or more ahead of another's told step is
	// not late on it)
	static constexpr size_t kept_steps = 4;
	std::array<std::pair<int32_t, uint64_t>, kept_steps> step_times{ { { no_step, 0 }, { no_step, 0 }, { no_step, 0 }, { no_step, 0 } } };
	uint64_t went_on_ = 0;
	bool snapshot = false;
	int32_t checkpoint_snapshot_step_ = no_step;
};

}	// namespace protocol
