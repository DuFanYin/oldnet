// What a node's evidence says of a request (Evidence): the world the integrated model's definitions are over
// (spec/integrated/Integrated.tla, its w), as this node has it. The rules read it alone: what is needed (need.h),
// what a node holds and makes (hold_rule.h), what it drops (drop_rule.h). Of the other shards it says what this
// node heard; of its own shard and stage what this node knows. Whatever is approximate in it is so where it is
// built from the node's facts; the rules are exact on it.
#pragma once
#include <cstdint>
#include <iterator>
#include <set>
#include <vector>

#include "protocol/msg.h"

namespace protocol {

struct Evidence {
	int G = 1, P = 1;		// the layout's stages, and shards a stage: shard q is of stage q / P
	int32_t steps = INT32_MAX;	// the request's steps (L; INT32_MAX: not known yet)
	int32_t collected = 0;		// the tokens collected are those of the steps before this one (ct)
	bool ended = false;		// every token is collected: nothing else of the request is needed (Ended)
	int32_t common = -1;		// the common checkpoint (fr; -1: the empty state)
	// By shard: its front, the newest state a node believed to be on it holds, in memory or storage (Front; -1: the
	// empty state); the start state of the earliest step it must make (StartStateOf(w, q, j) of the least j with
	// MustMake(w, q, j); NO_STATE: none); whether it must start over (MustStartOver). Of this node's own shard Need
	// works the last two out.
	std::vector<int32_t> front, start_state;
	std::vector<bool> must_start_over;
	// This node's shard (-1: none) and its newest state (NO_STATE: none); of the shard, the states the nodes on it that
	// are up hold in memory (this node's among them; -1: the empty state) and the checkpoints of it a storage holds
	int shard = -1;
	int32_t mine = NO_STATE;
	std::set<int32_t> memory, storage;
	// Of this node's stage, the steps whose sum a node that is up holds (HeldUp(w, Sum(g, k))); of its shard, those
	// whose partial sum one holds (HeldUp(w, Part(q, k)))
	std::set<int32_t> sums, parts;

	int stage(int q) const { return q / P; }
	// the state of this node's shard after step k can be had now (StateAvailable): the empty state, or one in a memory
	// or a storage
	bool state_available(int32_t k) const { return k == -1 || memory.count(k) || storage.count(k); }
	// the start state of step j of this node's shard (StartStateOf): the newest state before it that can be had now
	int32_t start_state_of(int32_t j) const
	{
		int32_t a = -1;
		for (const std::set<int32_t> *s : { &memory, &storage }) {
			auto it = s->lower_bound(j);
			if (it != s->begin() && *std::prev(it) > a)
				a = *std::prev(it);
		}
		return a;
	}
};

}	// namespace protocol
