// The layout of a run: the shards, the nodes and what each stores. No model, no addresses; the settings are Settings'
// (settings.h).
//
// A shard is (g, k): stage g of G, rank k of P; shard number q = g * P + k. A node is on a shard, or on none while it
// holds a request's coordinator role (protocol/node.h); with its memory empty it loads its home shard, n mod S.
#pragma once
#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>

namespace protocol {

struct Layout {
	int G = 1, P = 1, S = 1, N = 1;
	std::vector<std::set<int>> stores;	// by node: the shards its storage holds at the start
	std::vector<std::vector<int>> storers;	// by shard: the nodes whose storage holds it at the start (stores turned round)
	int store = 1, store_cap = 1;		// shards stored at the start, at most
	// The stages whose layers read a table (model/tables.h, a few rows of it a token): layer 0's the token embeddings,
	// the PLE layer's the n-gram table. They follow the division of the layers, which the model's budget makes: the
	// runtime sets them from its plan's (read_plan); stage 0 alone unless set (the simulation's model reads no tables,
	// its stage 0 standing for one whose layers read both, as stage 0 of 14 x 16 or 20 x 16 does)
	std::vector<int> table_stages{ 0 };
	bool reads_tables(int g) const { return std::find(table_stages.begin(), table_stages.end(), g) != table_stages.end(); }

	// The endpoints of a run, the one place that says what a number stands for: the nodes are 0 .. N - 1 (a request's
	// coordinator is a role one of them holds); a requester (who asks a request and takes its tokens, outside the nodes)
	// is any number from N on
	bool is_node(int e) const { return e >= 0 && e < N; }
	bool is_requester(int e) const { return e >= N; }

	int home(int n) const { return n % S; }
	// whether node n, on shard `on` (holding a coordinator's role: on none), keeps shard q's checkpoints off the shard,
	// where the group keeps such copies (Terms::checkpoint_copies): its storage holds q's weights, and it is not on q.
	// The nodes q goes to once its own are lost; what a node goes by and what the coordinator counts on of it
	bool keeps_copies(int n, bool role, int on, int q) const { return n >= 0 && n < (int)stores.size() && stores[(size_t)n].count(q) > 0 && (role || on != q); }
	// whether node n's storage holds the tables stage g reads (none if it reads none): it holds a shard of stage g by
	// the layout, and those tables once with it, however many it holds. A shard pulled moves its weights alone: a node
	// on a shard of such a stage that does not hold its tables has each step's rows of one that does (R(g, i),
	// protocol/names.h)
	bool holds_tables(int n, int g) const
	{
		if (n < 0 || n >= (int)stores.size() || !reads_tables(g))
			return false;
		for (int q : stores[n])
			if (stage(q) == g)
				return true;
		return false;
	}
	// ... the tables of any stage
	bool holds_tables(int n) const
	{
		for (int g : table_stages)
			if (holds_tables(n, g))
				return true;
		return false;
	}
	int stage(int q) const { return q / P; }
	int rank(int q) const { return q % P; }
	int shard(int g, int k) const { return ((g % G + G) % G) * P + k; }
	bool first_stage(int q) const { return q / P == 0; }
	bool last_stage(int q) const { return q / P == G - 1; }
	// The head (head_round, protocol/names.h): stage g's partner (g < G - 1), the last stage's shard of rank g mod P,
	// a stage to each rank in turn. Its part of the head's all-reduce is its own best followed by the best of each of
	// those stages' shards' rows of the head's input. The shards of the stages the last stage's shard q is the partner of, in shard order (none
	// for q of another stage); last shard a is the partner of shard b's stage
	int head_from(int g) const { return shard(G - 1, g % P); }
	std::vector<int> head_served(int q) const;
	bool head_serves(int a, int b) const { return last_stage(a) && !last_stage(b) && head_from(stage(b)) == a; }
	// shard q's neighbours, the shards it exchanges values with, q too: its stage's and the stages' before and after
	// (with several shards a stage, every shard of them: the handoff; the last stage and stage 0, adjacent by the
	// tokens, of the same rank), and the head's: its stage's partner, or, of a shard of the last stage, the shards of
	// the stages it is the partner of; none for a q that is no shard. The nodes on them are q's nodes' neighbours
	// (Directory::neighbours).
	std::vector<int> neighbour_shards(int q) const;
	bool neighbours(int a, int b) const;	// b is one of neighbour_shards(a) (and a of b's)
};

// The target layout: the model in 20 stages of 16 shards (320), each shard on two nodes and one node more for the
// coordinator's role (641 nodes), each node storing five shards; a simulation and the odds take it unless told otherwise
struct TargetLayout {
	static constexpr int G = 20, P = 16, replication = 2, spares = 1, store = 5;
};

// The blocks of homes the nodes' storage holds: the S homes in ceil(S / c) blocks of consecutive homes, as even as can be,
// c at most each. Block b is homes [starts[b], starts[b + 1]): the vector has one more entry than there are blocks.
// Blocks, not each node its home and the c - 1 after it: when many nodes fail at once, the shards' sets of storers do
// not overlap, so fewer kill sets take all of one (the odds a layout survives: experiments/predict/survival_odds.cpp)
std::vector<int> block_starts(int S, int c);

// G stages of P shards, N nodes (node n's home shard is n mod S), each storing the shards of its home's block (at most c)
Layout block_layout(int G, int P, int N, int c);

}	// namespace protocol
