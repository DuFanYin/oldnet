// The drop rule (spec/integrated/Integrated.tla, MustKeep and DropUnneededValues): a node drops only what is not
// needed. What it must keep (must_keep), what the cache keeps besides, for speed alone (cache_keeps), and what its
// storage keeps (storage_keeps_checkpoint), by what its evidence says (Evidence) and what is needed (Need). Its newest
// state it always keeps; the request ended, nothing.
#pragma once
#include <algorithm>
#include <cstdint>

#include "protocol/msg.h"
#include "protocol/node/evidence.h"
#include "protocol/node/kept_values.h"
#include "protocol/node/need.h"
#include "protocol/settings.h"

namespace protocol {

// Value n, which this node holds, must be kept (MustKeep): the request has not ended, and n is needed, or it is a
// partial sum of the step this node is in the middle of (it holds the state after the step before). sum_here: this
// node holds the sum that stands for n.
inline bool must_keep(const Evidence &ev, const Need &need, const ValueName &n, bool sum_here)
{
	if (ev.ended)
		return false;
	return need.needed(n, sum_here) ||
	       (n.kind == V_PARTIAL && n.allreduce != HEAD_ALLREDUCE && ev.mine != NO_STATE && n.step - 1 == ev.mine);
}

// Value n, of T tokens, which this node made (mine), is kept for speed by the cache: for steps_kept steps after the last
// stage's front (a prompt's chunk chunks_kept; M: the prompt's steps; KeptValues::keep_of). A shard that must start
// over from a checkpoint then finds the values of the steps after it still held, and the shards before it need not make
// them again. Dropped, they cost time, not the request.
inline bool cache_keeps(const Evidence &ev, const ValueName &n, bool mine, int T, int32_t M, const Settings &set)
{
	if (ev.ended || !mine)
		return false;
	int32_t last = -1;
	for (int q = (ev.G - 1) * ev.P; q < ev.G * ev.P; q++)
		last = std::max(last, ev.front[(size_t)q]);
	return (int64_t)n.step > (int64_t)last - KeptValues::keep_of(n.step, T, M, set);
}

// The storage keeps the request's checkpoint after step c (DropUnneededValues): from the common checkpoint on, until
// the request ends
inline bool storage_keeps_checkpoint(const Evidence &ev, int32_t c) { return !ev.ended && c >= ev.common; }

}	// namespace protocol
