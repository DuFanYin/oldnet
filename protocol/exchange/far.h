// How far each node's log of a request is put at the stage it is on, as it says (LogTo::shared): the nodes of a stage by how
// far, and of those as far by their ids. Whether a node holds a step's values is of the node, not of the value's name: a
// step's sums and what its stage takes and hands on are in its log or they are not. So this one order, brought up to one
// node at a time as it says more, answers for every name who holds it; nothing is kept of a name's candidates.
#pragma once
#include <climits>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

class Far {
public:
	Far(int stages, int32_t nodes) : of_((size_t)stages), at_((size_t)nodes, { -1, NONE }) {}
	bool operator==(const Far &) const = default;
	void says(int32_t x, int stage, int32_t to)	// node x, on this stage, says so (stage -1: it says nothing now)
	{
		auto &[g, was] = at_[(size_t)x];
		if (g == stage && was == to)
			return;
		if (g >= 0)
			of_[(size_t)g].erase({ was, x });
		if (stage >= 0)
			of_[(size_t)stage].insert({ to, x });
		g = stage, was = to;
	}
	int32_t most(int stage) const { return stage < 0 || of_[(size_t)stage].empty() ? NONE : of_[(size_t)stage].rbegin()->first; }
	// a node of the stage whose log holds this step: of those that will do, the first from node `turn` on, the least far
	// before the farther, and round (-1: none)
	template <class Do> int32_t holder(int stage, int32_t step, int32_t turn, Do will_do) const
	{
		if (most(stage) < step)
			return -1;
		const auto &of = of_[(size_t)stage];
		const auto from = of.lower_bound({ step, turn });
		for (auto it = from; it != of.end(); ++it)
			if (will_do(it->second))
				return it->second;
		for (auto it = of.lower_bound({ step, INT_MIN }); it != from; ++it)
			if (will_do(it->second))
				return it->second;
		return -1;
	}
	// ... and one whose log does not yet, the farthest first
	template <class Do> int32_t nearest(int stage, int32_t step, Do will_do) const
	{
		if (stage < 0)
			return -1;
		const auto &of = of_[(size_t)stage];
		for (auto it = std::make_reverse_iterator(of.lower_bound({ step, INT_MIN })); it != of.rend(); ++it)
			if (will_do(it->second))
				return it->second;
		return -1;
	}

	// what a run keeps of it at most, as the node's budget counts it (Node::held_most): of each node its stage and how
	// far, and its place among its stage's (a set's)
	static uint64_t held_most(int32_t nodes) { return (uint64_t)nodes * (8 + 48); }

private:
	std::vector<std::set<std::pair<int32_t, int32_t>>> of_;	// by stage
	std::vector<std::pair<int, int32_t>> at_;		// by node: the stage, and how far
};

}	// namespace protocol
