// The layout of a run: its shards, its nodes and what each node stores; no model, no addresses. A shard is (g, k),
// stage g of G and rank k of P, numbered q = g * P + k. A node is on one shard; with nothing loaded it loads its home
// shard, n mod S.
#pragma once
#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>

namespace protocol {

// How a node's storage differs from what the layout assigns it. The layout says what each storage held at the start;
// the node says what its own holds now (a wiped storage holds nothing until it is refilled; a node that moved holds the
// shard it fetched). Default-constructed: exactly as the layout. For weights and tables the report is complete, shard
// by shard and stage by stage: storages are their only source, so what no node reports is neither asked for nor counted
// on.
struct OffLayout {
	uint32_t lacks = 0;		// bitmask over the shards the layout assigns it, ascending: weights not held
	// bitmask over the stages whose tables the layout assigns it, in table_stages order (Layout::tables_bit):
	// tables it does not hold
	uint32_t no_tables = 0;
	// bitmap over all shards, cut after the last one set: weights it holds beyond the layout's
	std::vector<uint8_t> more;
	bool holds_besides(int32_t q) const { return q >= 0 && (size_t)q / 8 < more.size() && (more[(size_t)q / 8] >> (q % 8) & 1); }
	void hold_besides(int32_t q)
	{
		more.resize(std::max(more.size(), (size_t)q / 8 + 1));
		more[(size_t)q / 8] |= (uint8_t)(1u << (q % 8));
	}
	std::vector<int32_t> besides() const	// the shards set in `more`, ascending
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
// Upper bound on a layout's shards: every datagram carries its sender's OffLayout, one bit per shard, and must leave
// room for the rest of its header (checked in protocol/transport/datagram.h).
constexpr int shards_most = 512;

struct Layout {
	int G = 1, P = 1, S = 1, N = 1;
	std::vector<std::set<int>> stores;	// by node: the shards its storage holds at the start
	std::vector<std::vector<int>> storers;	// by shard: the nodes that store it at the start (stores inverted)
	int store = 1;		// the most shards a node stores at the start
	// The stages whose layers read a table (a few rows per token): layer 0 reads the token embeddings, the PLE
	// layer the n-gram table. Which stages those are follows from how the layers are divided, so the runtime sets
	// it from its plan. The default is stage 0 alone: the simulator's model reads no tables, and its stage 0 stands
	// for a stage that reads both.
	std::vector<int> table_stages{ 0 };
	bool reads_tables(int g) const { return std::find(table_stages.begin(), table_stages.end(), g) != table_stages.end(); }

	// Endpoint numbers: the nodes are 0 .. N - 1; any number from N up is a requester (it submits a request and
	// collects its tokens).
	bool is_node(int e) const { return e >= 0 && e < N; }
	bool is_requester(int e) const { return e >= N; }

	int home(int n) const { return n % S; }
	// Whether the layout assigns node n the tables stage g reads (false if g reads none): it does when n stores a
	// shard of stage g, one copy however many such shards. Fetching a shard moves its weights only: a node that
	// serves a shard of such a stage without the tables gets each step's rows, R(g, i), from a node that holds
	// them.
	bool holds_tables(int n, int g) const
	{
		if (n < 0 || n >= (int)stores.size() || !reads_tables(g))
			return false;
		for (int q : stores[n])
			if (stage(q) == g)
				return true;
		return false;
	}
	// Whether the layout assigns node n any tables.
	bool holds_tables(int n) const
	{
		for (int g : table_stages)
			if (holds_tables(n, g))
				return true;
		return false;
	}
	// Stage g's bit in node n's OffLayout::no_tables: the stages whose tables the layout assigns n are numbered in
	// table_stages order. 0 if g's are not among them.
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
	// Whether node n holds stage g's tables, by its report `o`.
	bool holds_tables(int n, const OffLayout &o, int g) const
	{
		const uint32_t bit = tables_bit(n, g);
		return bit && !(o.no_tables & bit);
	}
	// The stages whose tables the layout assigns node n.
	std::set<int> tables_held(int n) const
	{
		std::set<int> out;
		for (int g : table_stages)
			if (holds_tables(n, g))
				out.insert(g);
		return out;
	}
	// Whether node n holds shard q's weights, by its report `o`.
	bool stores_weights(int n, const OffLayout &o, int q) const
	{
		if (n >= 0 && n < (int)stores.size())
			if (auto it = stores[(size_t)n].find(q); it != stores[(size_t)n].end())
				return !(o.lacks >> std::distance(stores[(size_t)n].begin(), it) & 1);
		return o.holds_besides(q);
	}
	// The shards whose weights node n holds, by its report `o`.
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
	// Node n's report for a storage that holds the weights of `held` and the tables of the stages `tables`.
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
	// The head's all-reduce (head_round) is gathered by the last stage. head_from(g): the last-stage shard that
	// gathers for stage g < G - 1: rank g mod P, so the stages are spread over the ranks. head_served(q): the
	// shards last-stage shard q gathers for, ascending (empty for any other q). head_serves(a, b): a gathers for
	// b's stage. A gatherer's partial sum is its own argmax followed by the argmax of each shard it gathers for.
	int head_from(int g) const { return shard(G - 1, g % P); }
	std::vector<int> head_served(int q) const;
	bool head_serves(int a, int b) const { return last_stage(a) && !last_stage(b) && head_from(stage(b)) == a; }
	// The shards q exchanges values with, q included, ascending: its own stage's; every shard of the stage before
	// and of the stage after (stage output, handoff); the same rank one stage on and one stage back, wrapping, so
	// that the last stage and stage 0 are adjacent (tokens); its head gatherer, or the shards it gathers for. Empty
	// if q is not a shard.
	std::vector<int> neighbour_shards(int q) const;
	bool neighbours(int a, int b) const;	// b is in neighbour_shards(a); symmetric
};

// The target layout: 20 stages of 16 shards (320), each shard on two nodes (640 nodes), each node storing eight shards.
// The default of the simulator and of the survival odds.
struct TargetLayout {
	static constexpr int G = 20, P = 16, replication = 2, spares = 0, store = 8;
};

// Storage blocks: the S home shards cut into ceil(S / c) runs of consecutive homes, as even as possible, at most c
// each. Block b is homes [starts[b], starts[b + 1]), so the result has one entry more than there are blocks. Blocks,
// rather than each node storing its home and the c - 1 after it: the shards' sets of storers then never partly overlap,
// so fewer sets of simultaneous failures take every storer of some shard (experiments/predict/survival_odds.cpp).
std::vector<int> block_starts(int S, int c);

// G stages of P shards and N nodes; node n's home is n mod S, and it stores its home's block (at most c shards). Throws
// std::invalid_argument for more shards per storage or per layout than a datagram can report.
Layout block_layout(int G, int P, int N, int c);

}	// namespace protocol
