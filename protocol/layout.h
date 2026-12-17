// The layout of a run: the shards, the nodes, each one's domain and what it stores. No model, no addresses; a
// node's link is Link's (link.h), the settings Settings' (settings.h).
//
// A shard is (g, k): stage g of G, rank k of P; shard number q = g * P + k. A node is on a shard, or on none while it
// holds a request's client (protocol/succession.h); with its memory empty it loads its home shard, n mod S.
//
// A domain is a set of nodes that fail together and that a multicast reaches: the nodes under one access switch
// (docs/protocol.md). Each node's is a fact of the network, given (the plan's node lines, the simulation); one
// domain when none is. Two rules follow from the domains, here only: the copies of a thing (a shard's nodes,
// its storage, its checkpoints) go into as many domains as they can (what each node stores: set_domains), and a
// node near another is one in its domain (same_domain). With one domain both are as if there were none.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <vector>

namespace protocol {

struct Layout {
	int G = 1, P = 1, S = 1, N = 1;
	std::vector<std::set<int>> stores;	// by node: the shards its storage holds at the start
	int store = 1, store_cap = 1;		// shards stored at the start, at most
	// The stages whose layers read a table (model/tables.h, a few rows of it a token): layer 0's the token embeddings,
	// the PLE layer's the n-gram table. They follow the division of the layers, which the model's budget makes: the
	// runtime sets them from its plan's (read_plan); stage 0 alone unless set (the simulation's model reads no tables,
	// its stage 0 standing for one whose layers read both, as stage 0 of 14 x 16 or 20 x 16 does)
	std::vector<int> table_stages{ 0 };
	bool reads_tables(int g) const { return std::find(table_stages.begin(), table_stages.end(), g) != table_stages.end(); }

	// The endpoints of a run, the one place that says what a number stands for: the nodes are 0 .. N - 1; the client
	// node n's device holds (a request's, the role a node takes on: protocol/succession.h) is N + n; a requester (who
	// asks a request and takes its tokens, outside the nodes) is any number from 2N on
	bool is_node(int e) const { return e >= 0 && e < N; }
	bool is_client(int e) const { return e >= N && e < 2 * N; }
	bool is_requester(int e) const { return e >= 2 * N; }
	int client_of(int n) const { return N + n; }	// the client node n's device holds
	int device_of(int e) const { return is_node(e) ? e : is_client(e) ? e - N : -1; }	// its node (-1: a requester)

	int home(int n) const { return n % S; }
	// Each node's domain (by node), set once the shards, the nodes and `store` are, and with them what each node
	// stores: its home shard; then, along its rank, the shards of the stages after its home's of which no home node
	// is in its domain (a copy of each where they have none), up to `store`; short of that, the shards after its
	// home in order (as with one domain). The stages' nodes of one domain each give the same shards their copies.
	void set_domains(std::vector<int> by_node);
	// endpoint e's domain: its device's (a client's is its node's); -1: a requester, or a node the layout does not place
	int domain_of(int e) const
	{
		const int n = device_of(e);
		return n >= 0 && n < (int)domains.size() ? domains[n] : -1;
	}
	bool same_domain(int a, int b) const { return domain_of(a) >= 0 && domain_of(a) == domain_of(b); }
	bool several_domains() const { return several; }	// more than one: a multicast does not reach every node
	// a multicast from node a reaches x: x is in a's domain (with one domain: always)
	bool multicast_reaches(int a, int x) const { return !several || same_domain(a, x); }
	int homes_in(int d, int g) const;	// the nodes in domain d whose home shard is on stage g
	// whether node n, on shard `on`, is a giver of shard q's checkpoints (The holders, node_states.cpp): on it, or storing
	// it by the layout. A node pulls a checkpoint from the givers its directory has, and those its client told it of
	// (StateRecovery::holders). Without any_holder (Settings) a client counts only the checkpoints these say
	// they have (ShardSummary::common_checkpoint), and a node keeps a checkpoint only while it is one of them
	// (StoredCheckpoints::keeps_checkpoints_of, move_to)
	bool gives_checkpoint(int n, int on, int q) const
	{
		return on == q || (n >= 0 && n < (int)stores.size() && stores[n].count(q));
	}
	// whether node n's storage holds the tables stage g reads (none if it reads none): it holds a shard of stage g by
	// the layout, and those tables once with it, however many it holds. A fetch moves a shard's weights alone: a node
	// on a shard of such a stage that does not hold its tables reads each step's rows from one that does
	// (runtime/node/rows.h)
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
	// The head (protocol/msg.h, HEAD_ALLREDUCE): stage g's partner (g < G - 1), the last stage's shard of rank g mod P,
	// a stage to each rank in turn. Its nodes push the stage the head's input and take the best of each of the stage's
	// shards' rows of it. The shards of the stages the last stage's shard q is the partner of, in shard order (none
	// for q of another stage); last shard a is the partner of shard b's stage
	int head_from(int g) const { return shard(G - 1, g % P); }
	std::vector<int> head_served(int q) const;
	bool head_serves(int a, int b) const { return last_stage(a) && !last_stage(b) && head_from(stage(b)) == a; }
	// shard q's neighbours, the shards it exchanges values with, q too: its stage's and the same rank's of the stages
	// before and after (the last stage and stage 0 are adjacent), and the head's: its stage's partner, or, of a shard
	// of the last stage, the shards of the stages it is the partner of; none for a q that is no shard. The nodes on
	// them are q's nodes' neighbours (Directory::neighbours). (Near is of nodes: in one domain, same_domain.)
	std::vector<int> neighbour_shards(int q) const;
	bool neighbours(int a, int b) const;	// b is one of neighbour_shards(a) (and a of b's)

private:
	std::vector<int> domains;		// by node (set_domains)
	bool several = false;
	std::map<std::pair<int, int>, int> homes;	// by (domain, stage): homes_in
};

// G stages of P shards, N nodes (node n's home shard is n mod S), each storing c shards (Layout::set_domains),
// in domains of domain_size nodes in order (0: one domain). A replica's nodes are S in order: domains of S nodes or
// fewer put a shard's nodes in as many domains, and of a multiple of P a replica's stage in one.
Layout ring_layout(int G, int P, int N, int c, int domain_size);

// The nodes that hold the tables stage g reads (Layout::holds_tables) in the order node n asks them for rows
// (runtime/node/rows.h): those in n's domain first, then the rest, each part round from n's place
std::vector<int> rows_order(const Layout &lay, int n, int g);

}	// namespace protocol
