// The hold rule (spec/integrated/Integrated.tla, "The hold rule"): a node holds every value its shard needs, pulling it
// from a node that has it, or making it from the newest state it can have before it (its start state), the earlier
// steps first. What a node may do now, by what its evidence says (Evidence) and what is needed (Need): whether its shard
// must start over (must_start_over) or another must (no_shard_must_start_over: moving forward waits while one must),
// whether step i leads toward a step its shard must make or toward its front (step_toward_must_make_or_front), whether
// it takes its shard's front (catch_up). How it does them is the compute side's, transport's and storage's.
#pragma once
#include <cstdint>

#include "protocol/msg.h"
#include "protocol/node/evidence.h"
#include "protocol/node/need.h"

namespace protocol {

// This node's shard must start over (MustStartOver): it must make a step, and no node on it that is up holds in memory
// the start state of the earliest such step. It takes that state then: from storage, from another node, at worst the
// empty state.
inline bool must_start_over(const Evidence &ev, const Need &need)
{
	const int32_t j = need.first_make(0);
	return ev.shard >= 0 && j != NO_STATE && !ev.memory.count(ev.start_state_of(j));
}

// No shard must start over (NoShardMustStartOver): this node's, as it works it out, nor any other, as heard
inline bool no_shard_must_start_over(const Evidence &ev, const Need &need)
{
	if (must_start_over(ev, need))
		return false;
	for (size_t q = 0; q < ev.must_start_over.size(); q++)
		if ((int)q != ev.shard && ev.must_start_over[q])
			return false;
	return true;
}

// Step i leads toward a step this node's shard must make or toward its front (StepTowardMustMakeOrFront): on the way to
// a step its shard must make, from that step's start state, which is the state after step i - 1; or catching up to its
// shard's front from its own newest state. Not while its shard must make an earlier step. (Of the steps it must make
// from i on, the earliest has the least start state: if that is not the state after i - 1, none's is.)
inline bool step_toward_must_make_or_front(const Evidence &ev, const Need &need, int32_t i)
{
	if (ev.shard < 0)
		return false;
	const int32_t first = need.first_make(0), j = need.first_make(i);
	if (first != NO_STATE && first < i)
		return false;
	return (j != NO_STATE && ev.start_state_of(j) == i - 1) ||
	       (i <= ev.front[(size_t)ev.shard] && ev.mine != NO_STATE && i - 1 == ev.mine);
}

// This node takes its shard's front (CatchUp's condition): it is behind it, the front can be had now, and its shard
// must make no step up to the front
inline bool catch_up(const Evidence &ev, const Need &need)
{
	if (ev.shard < 0)
		return false;
	const int32_t f = ev.front[(size_t)ev.shard], j = need.first_make(0);
	return f > (ev.mine == NO_STATE ? -2 : ev.mine) && ev.state_available(f) && !(j != NO_STATE && j <= f);
}

}	// namespace protocol
