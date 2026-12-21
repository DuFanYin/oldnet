// A request's values as a graph (the world's facts: the layout and the request's steps; no settings, no state): who
// makes a value, who may hold it, what a step takes, and what a node holds by its record.
//
// A node on shard q, stage g, makes step i from the KV cache after step i - 1 and the step's input: at stage 0 its
// tokens (the prompt's chunk, or the token of the step before), else what stage g - 1 hands on, H(g - 1, i), and with
// several shards a stage the handoff's sum S(g - 1, handoff, i) (or its parts A(q', handoff, i), which this node's
// compute side adds). On a stage that reads tables a node that holds none takes the step's rows R(g, i) of one that
// does. At each of its stage's all-reduces j it makes its part A(q, j, i) and takes the sum S(g, j, i), or every other
// shard's part; in slices, of rank r, slice r of every other shard's part, from which it makes the sum's slice r, and
// the sum's other slices, each of the shards of its rank (or of a node that holds the sum). A stage before the last ends its step with its part of the handoff; the last stage, at a step that
// gives a token, with the head's all-reduce: each of its shards' part is its own best and those of the shards it is the
// partner of (Layout::head_served), which make theirs of the head's input H(G - 1, i), at any time, with no KV cache.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "protocol/layout.h"
#include "protocol/names.h"

namespace protocol {

class Graph {
public:
	explicit Graph(const Layout &l) : layout(l) {}
	const Layout &layout;

	int LAST() const { return layout.G - 1; }
	std::vector<int32_t> shards_of(int g) const
	{
		std::vector<int32_t> out;
		for (int k = 0; k < layout.P; k++)
			out.push_back(g * layout.P + k);
		return out;
	}
	// stage g hands off: a stage before the last, of several shards a stage
	bool hands_off(int g) const { return g < layout.G - 1 && layout.P > 1; }
	// the stage that adds all-reduce j's parts of stage g: the handoff's, the next one
	int adding_stage(int g, uint8_t j) const { return j == handoff_round ? g + 1 : g; }

	// what a node of stage g that holds no tables of it takes of another for step i (none: it reads its own, or none)
	bool takes_rows(int node, int g) const { return layout.reads_tables(g) && !layout.holds_tables(node, g); }

	// the nodes that may hold a value by the layout: those on its shard by their home, or on its stage; those whose
	// storage holds it; the requester of a request and its tokens. guests: the nodes on a shard not their home, as the
	// coordinator tells them
	std::vector<int32_t> candidates(const Name &n, const std::map<int32_t, std::set<int32_t>> &guests) const;
	std::vector<int32_t> nodes_on(int32_t q, const std::map<int32_t, std::set<int32_t>> &guests) const;
	std::vector<int32_t> nodes_of_stage(int g, const std::map<int32_t, std::set<int32_t>> &guests) const;

	// what a node holds by its record r (from: the node, which says s of itself; told: what it was told of the lane r is
	// of; K: the retention): what it made of the steps after its KV cache's since, within retention, in the attempt it
	// follows. Never more than it holds; less when it holds a value its record does not show (a value of a shard it left,
	// a part it took of another)
	bool holds(int32_t from, const Self &s, const LaneRecord &r, const Told &told, int K, const Name &n) const;
	// ... or will have it, by its record: a value of a step after its KV cache, of the stage or shard it is on (a sum's
	// slice: of the shard of its rank), in the attempt it follows; what it makes on demand: the head's part of its shard,
	// the tables' rows, a shard's weights
	bool makes(int32_t from, const Self &s, const LaneRecord &r, const Told &told, const Name &n) const;

private:
	// r made step i of stage g and keeps its values: it follows the attempt, its KV cache went from before i to i or past
	bool made(const Self &s, const LaneRecord &r, const Told &told, int K, int g, int32_t i) const;
};

}	// namespace protocol
