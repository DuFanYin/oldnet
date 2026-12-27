// How far each node's log of a request is put at the stage it is on, as the node says (LogTo::shared): per stage, the
// nodes ordered by how far, then by id.
#pragma once
#include <climits>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

// Whether a node holds a step's values depends on the node, not on the value's name: a step's sums and what its stage
// takes and hands on are in its log or they are not. So this one index, updated one node at a time as it says more,
// tells for every name who holds it; nothing is kept per name.
class Far {
public:
	Far(int stages, int32_t nodes) : of_((size_t)stages), at_((size_t)nodes, { -1, NONE }) {}
	bool operator==(const Far &) const = default;
	// node x, on this stage, says its log is put through step `to` (stage -1: it says nothing now)
	void says(int32_t x, int stage, int32_t to)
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
	// A node of the stage whose log holds this step: of those for which will_do is true, the first from (step,
	// turn) on in the order, so the least far before the farther, wrapping (-1: none).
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
	// A node of the stage whose log does not hold this step yet: the farthest for which will_do is true (-1: none).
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

	// Memory budget (Node::held_most), per node: its stage and how far, and its place in its stage's set.
	static uint64_t held_most(int32_t nodes) { return (uint64_t)nodes * (8 + 48); }

private:
	std::vector<std::set<std::pair<int32_t, int32_t>>> of_;	// by stage
	std::vector<std::pair<int, int32_t>> at_;		// by node: the stage, and how far
};

}	// namespace protocol
