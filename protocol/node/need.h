// What of a request is needed now (Need): the integrated model's Uses, NeededSum, WantedSum, NeededPart and MustMake
// (spec/integrated/Integrated.tla), on what this node's evidence says (Evidence), seen from a node on a shard: its
// stage's sums, the steps its shard must make, and whether a value it holds is needed (need.cpp tells how each kind of
// value is). Worked out once, over the steps where the answer is not plain, and asked of then.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/msg.h"
#include "protocol/node/evidence.h"

namespace protocol {

class Need {
public:
	explicit Need(const Evidence &ev);	// ev outlives it

	// Shard q uses the values of step k (Uses(w, q, k, j0)): its front is before k, or it must make step j0 or one
	// after and can start it only before k. Of this node's shard as the model says; of another as heard (its front and
	// the start of the earliest step it must make), which says it uses them whenever the model may: from that start on,
	// whichever step it must make. And whether some shard of stage g does.
	bool uses(int q, int32_t k, int32_t j0) const;
	bool stage_uses(int g, int32_t k, int32_t j0) const;
	// Of this node's stage: its sum of step k is needed (NeededSum), and needed with nobody holding it (WantedSum,
	// which is NeededPart: the partial sums of it are needed)
	bool needed_sum(int32_t k) const;
	bool wanted_sum(int32_t k) const { return needed_sum(k) && !ev.sums.count(k); }
	// Of this node's shard: it must make step k (MustMake: its partial sum of it is wanted and nobody holds it), and
	// the earliest step at or after j it must make (NO_STATE: none)
	bool must_make(int32_t k) const { return k >= 0 && first_make(k) == k; }
	int32_t first_make(int32_t j) const;
	// value n, which this node holds, is needed (Needed; of its own stage, what it hands on and its all-reduce sums
	// together while NeededSum holds: need.cpp); sum_here: this node holds the sum that stands for it
	bool needed(const ValueName &n, bool sum_here) const;

private:
	const Evidence &ev;
	int g = -1;			// this node's stage (-1: on no shard; then nothing is needed of it)
	int32_t hi = 0;			// from this step on, every step is needed and nobody has made one
	std::vector<char> sum_;		// needed_sum of the steps before hi
	std::vector<int32_t> next_;	// first_make of the steps up to hi

	// shard q, another than this node's, uses the values of the steps after this one, as heard: the lower of its front
	// and the start of the earliest step it must make
	int32_t used_after(int q) const;
	// the sum of stage h of step k is needed (NeededSum): of this node's stage as worked out, of another as heard
	bool step_needed(int h, int32_t k) const;
	// the sums of stage h's all-reduces of step k are needed by the stage itself: some shard of it uses step k's
	// values, or must make step k (its later all-reduces use the earlier sums)
	bool sums_needed(int h, int32_t k) const { return ev.P > 1 && stage_uses(h, k, k); }
	// the token of step k is still to be made: not collected, and no shard of the last stage has done the step (the
	// head's values, which are its parts: the model has no head)
	bool token_wanted(int32_t k) const;
};

}	// namespace protocol
