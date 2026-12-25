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

// What a node's storage holds where that is not what the layout has it hold: the layout tells what each storage held at
// the start, the node what its own holds now (a storage emptied holds nothing until the node has pulled it again; a
// node moved holds the shard it pulled).
// Nothing in it: as the layout. Of the weights and of the tables it says all, neither more nor less, each shard's and
// each stage's by themselves: they have no other source than the storages that hold them, and of what no node says it
// holds nothing is asked and nothing decided
struct OffLayout {
	uint32_t lacks = 0;		// the layout's shards whose weights it does not hold: a bit each, in their order
	// the stages whose tables the layout has it hold and it does not: a bit each, as the layout lists them
	// (Layout::tables_bit; no more of them than of its shards)
	uint32_t no_tables = 0;
	std::vector<uint8_t> more;	// the shards whose weights it holds besides: a bit each of all the shards, up to the last held
	bool holds_besides(int32_t q) const { return q >= 0 && (size_t)q / 8 < more.size() && (more[(size_t)q / 8] >> (q % 8) & 1); }
	void hold_besides(int32_t q)
	{
		more.resize(std::max(more.size(), (size_t)q / 8 + 1));
		more[(size_t)q / 8] |= (uint8_t)(1u << (q % 8));
	}
	std::vector<int32_t> besides() const	// those shards, ascending
	{
		std::vector<int32_t> out;
		for (size_t b = 0; b < more.size(); b++)
			for (int k = 0; k < 8; k++)
				if (more[b] >> k & 1)
					out.push_back((int32_t)(8 * b) + k);
		return out;
	}
	bool operator==(const OffLayout &) const = default;
};
// the shards of a layout at most: what a node says of its storage goes in every datagram it sends, a bit a shard, and
// leaves room there for what else a datagram says (protocol/transport/datagram.h)
constexpr int shards_most = 512;

struct Layout {
	int G = 1, P = 1, S = 1, N = 1;
	std::vector<std::set<int>> stores;	// by node: the shards its storage holds at the start
	std::vector<std::vector<int>> storers;	// by shard: the nodes whose storage holds it at the start (stores turned round)
	int store = 1;		// shards stored at the start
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
	// on a shard of such a stage whose weights it loaded with no tables of it in its storage has each step's rows of
	// one that holds them (R(g, i), protocol/base/names.h)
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
	// the bit of stage g's tables in what node n says its storage lacks of them (OffLayout::no_tables): the stages whose
	// tables the layout has it hold, as table_stages lists them; none if g's are not among them
	uint32_t tables_bit(int n, int g) const
	{
		uint32_t bit = 1;
		for (int t : table_stages)
			if (holds_tables(n, t)) {
				if (t == g)
					return bit;
				bit <<= 1;
			}
		return 0;
	}
	// ... as node n says of its storage (OffLayout): the layout's, but a stage's it says are not there
	bool holds_tables(int n, const OffLayout &o, int g) const
	{
		const uint32_t bit = tables_bit(n, g);
		return bit && !(o.no_tables & bit);
	}
	// the stages whose tables the layout has node n's storage hold
	std::set<int> tables_held(int n) const
	{
		std::set<int> out;
		for (int g : table_stages)
			if (holds_tables(n, g))
				out.insert(g);
		return out;
	}
	// whether node n's storage holds shard q's weights, as it says of it
	bool stores_weights(int n, const OffLayout &o, int q) const
	{
		if (n >= 0 && n < (int)stores.size())
			if (auto it = stores[(size_t)n].find(q); it != stores[(size_t)n].end())
				return !(o.lacks >> std::distance(stores[(size_t)n].begin(), it) & 1);
		return o.holds_besides(q);
	}
	// the shards node n's storage holds the weights of, as it says of it
	std::set<int> stored(int n, const OffLayout &o) const
	{
		std::set<int> out;
		if (n >= 0 && n < (int)stores.size())
			for (int q : stores[(size_t)n])
				if (stores_weights(n, o, q))
					out.insert(q);
		for (int32_t q = 0; q < (int32_t)(8 * o.more.size()); q++)
			if (o.holds_besides(q))
				out.insert(q);
		return out;
	}
	// what node n says of a storage that holds the weights of `held` and the tables of the stages `tables`
	OffLayout off_layout(int n, const std::set<int32_t> &held, const std::set<int32_t> &tables) const
	{
		OffLayout o;
		for (int g : table_stages)
			if (!tables.count(g))
				o.no_tables |= tables_bit(n, g);
		size_t k = 0;
		if (n >= 0 && n < (int)stores.size())
			for (int q : stores[(size_t)n])
				o.lacks |= (uint32_t)!held.count(q) << k++;
		for (int32_t q : held)
			if (!(n >= 0 && n < (int)stores.size() && stores[(size_t)n].count(q)))
				o.hold_besides(q);
		return o;
	}
	int stage(int q) const { return q / P; }
	int rank(int q) const { return q % P; }
	int shard(int g, int k) const { return ((g % G + G) % G) * P + k; }
	bool first_stage(int q) const { return q / P == 0; }
	bool last_stage(int q) const { return q / P == G - 1; }
	// The head (head_round, protocol/base/names.h): stage g's partner (g < G - 1), the last stage's shard of rank g mod P,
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
