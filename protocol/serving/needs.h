// What a lane's run lacks to go on, by name, and from when each holds it up: read off the run and the values in its
// memory alone. Where a value comes from is not said here.
#pragma once
#include <cstdint>
#include <utility>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/names.h"
#include "protocol/serving/run.h"

namespace protocol {

// From when a lacked value holds the node up. asked: from when it is asked for. stopped: from when its KV cache's
// computation stopped for it (KvCache::stopped_at): the all-reduce its step waits at, or the next step's input while no
// step runs. not_yet: it is asked ahead of the step that takes it, so that it is on its way when the step comes to it.
enum class HoldsUp : uint8_t { asked, stopped, not_yet };

// One thing a lane's run needs. needs() lists them from the lane's own state and the node's alone, in the order they
// are asked for: the request itself; else what its jobs for others are made of, each all-reduce of the step it
// computes, and for each of its next steps the step's input, the handoff of the stage before and its rows. A need says
// nothing of where what it lacks comes from.
//
// Of::log is a value its stage's log lacks and another node's log holds (Lane::fill). Whoever knows of the others' logs
// adds those after the rest; they are asked of its stage's nodes.
struct Need {
	enum class Of : uint8_t { request, jobs, round, value, log } of = Of::value;
	int32_t step = NONE;	// round: the step
	Round round;		// round: the all-reduce
	Name name;		// value, log: the one name (a step's input or its rows; a value its log lacks)
	HoldsUp holds_up = HoldsUp::asked;
};

std::vector<Need> needs(const Lane &l);
// a value its stage's log lacks, which holds nothing up
inline Need log_need(const Name &n)
{
	Need v;
	v.of = Need::Of::log;
	v.name = n;
	v.holds_up = HoldsUp::not_yet;
	return v;
}
// Whether the step it computes has the sum of every all-reduce of its own stage (the head's apart): then the next
// step's are asked for.
bool summed(const Lane &l);
// Everything the needs depend on: while it is the same, so are they. The key of whatever is cached from them.
struct NeedsBy {
	bool request = false;			// its header has the request itself
	int32_t shard = -1, loaded = -1;
	RequestId of;				// the lane's request
	int32_t cache = NONE, step = NONE;	// its KV cache; the step it computes (NONE: none)
	int waiting = -1;			// ... the all-reduce that step waits at (-1: none)
	bool summed = false;			// ... it has the sums of its own stage's all-reduces (summed)
	bool operator==(const NeedsBy &) const = default;
};
NeedsBy needs_by(const Lane &l);

// An all-reduce whose sum a run lacks, as an index (reduce): the sum, and the parts it is summed from here; in slices
// (Round::sliced), the slice of the sum its shard's rank makes, that rank's slice of every other shard's part, and the
// other slices of the sum. For each, whether the lane holds it (Lane::holds). What is lacked of an all-reduce follows
// from those flags alone, so a value that arrives is looked up at its own place, however many parts there are.
struct Reduce {
	struct Value {
		Name name;
		bool held = false;
		bool operator==(const Value &) const = default;
	};
	// it holds the whole sum: it lacks nothing of it, and nothing else here is kept up to date
	bool over = false;
	Value sum;
	std::vector<Value> parts;	// at the head's, first those its shard gathers, which make up its own part
	uint32_t gathers = 0;		// how many those are
	bool gathered = false;		// it holds its own part: it lacks none of them
	std::vector<Value> slices;	// in slices: the other slices of the sum
	std::vector<std::pair<int32_t, uint32_t>> of_shard;	// the parts' places, by shard, ascending
	// its places, in this order: the parts, the sum, the sum's other slices
	size_t size() const { return parts.size() + 1 + slices.size(); }
	bool lacks_part(size_t i) const { return !parts[i].held && !(i < gathers && gathered); }
	bool operator==(const Reduce &) const = default;
};
// reduce: the index of an all-reduce the lane's run takes part in, computed whole from the current state. held_other:
// repairs r after whether n, a value of the all-reduce, is held has changed. places: the places whose being lacked may
// have changed. Returns whether all of them may have: the all-reduce is over now, or no longer is.
Reduce reduce(const Lane &l, const Round &a);
bool held_other(const Lane &l, const Round &a, Reduce &r, const Name &n, std::vector<size_t> &places);

}	// namespace protocol
