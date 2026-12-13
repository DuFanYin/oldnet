// What the protocol knows of a run: the shards, the nodes, each one's domain and what it stores, the network's
// facts, and the settings. No model, no addresses.
//
// A shard is (g, k): stage g of G, rank k of P; shard number q = g * P + k. Every node is always on
// a shard; with its memory empty it loads its home shard, n mod S.
//
// A domain is a set of nodes that fail together and that a multicast reaches: the nodes under one access switch
// (docs/protocol.md). Each node's is a fact of the network, given (the plan's node lines, the simulation); one
// domain when none is. Two rules follow from the domains, here only: the copies of a thing (a shard's nodes,
// its storage, its checkpoints) go into as many domains as they can (what each node stores: set_domains), and a
// node near another is one in its domain (same_domain). With one domain both are as if there were none.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "protocol/settings.h"

struct Layout {
	int G = 1, P = 1, S = 1, N = 1;
	std::vector<std::set<int>> stores;	// by node: the shards its storage holds at the start
	int store = 1, store_cap = 1;		// shards stored at the start, at most
	// The network's facts, not settings: the run's plan says them (the device's port, the network's packets),
	// the simulation its links. A node's link, each way, Mbit/s: when what it sent has left it (a value asked
	// about while its pieces wait to go is on its way, for that long), the first pieces of a checkpoint or a
	// state it sends unasked (a millisecond of it), what a taker lets be asked and not come (a trip and a
	// millisecond of its link down, D3), and where an all-reduce goes in slices
	double link_mbit = 100;
	// the most bytes of data a message goes as a datagram with (more: TCP); a value goes in pieces of this many
	// (1200: each one IP packet of an MTU of 1500)
	int datagram_max = 1200;
	Settings set;

	int home(int n) const { return n % S; }
	// Each node's domain (by node), set once the shards, the nodes and `store` are, and with them what each node
	// stores: its home shard; then, along its rank, the shards of the stages after its home's of which no home node
	// is in its domain (a copy of each where they have none), up to `store`; short of that, the shards after its
	// home in order (as with one domain). The stages' nodes of one domain each give the same shards their copies.
	void set_domains(std::vector<int> by_node);
	// node n's domain (-1: a client, or a node the layout does not place)
	int domain_of(int n) const { return n >= 0 && n < N && n < (int)domains.size() ? domains[n] : -1; }
	bool same_domain(int a, int b) const { return domain_of(a) >= 0 && domain_of(a) == domain_of(b); }
	bool several_domains() const { return several; }	// more than one: a multicast does not reach every node
	int homes_in(int d, int g) const;	// the nodes in domain d whose home shard is on stage g
	// whether node n, on shard `on`, is a giver of shard q's checkpoints (D2, docs/protocol.md): on it, or
	// storing it by the layout. A node pulls a checkpoint from the givers its directory has, and those its
	// client told it of (NodeProtocol::checkpoint_holders). Without holders_give (Settings) a client counts only
	// the checkpoints these say they have (ClientProtocol::common_checkpoint), and a node keeps a checkpoint only
	// while it is one of them (NodeProtocol::keeps_checkpoints_of, move_to)
	bool gives_checkpoint(int n, int on, int q) const
	{
		return on == q || (n >= 0 && n < (int)stores.size() && stores[n].count(q));
	}
	// whether node n's storage holds the model's tables (model/tables.h: the token embeddings and the PLE n-gram
	// table, which stage 0 reads a few rows of a token): it holds a shard of stage 0 by the layout, and the tables
	// once with it, however many it holds. A fetch moves a shard's weights alone: a node on a shard of stage 0 that
	// does not hold the tables reads each step's rows from one that does (runtime/rows.h)
	bool holds_tables(int n) const
	{
		if (n < 0 || n >= (int)stores.size())
			return false;
		for (int q : stores[n])
			if (first_stage(q))
				return true;
		return false;
	}
	int stage(int q) const { return q / P; }
	int rank(int q) const { return q % P; }
	int shard(int g, int k) const { return ((g % G + G) % G) * P + k; }
	bool first_stage(int q) const { return q / P == 0; }
	bool last_stage(int q) const { return q / P == G - 1; }
	// the shards shard q exchanges values with, q too: its stage's and the same rank's of the stages before and
	// after (the last stage and stage 0 are adjacent); none for a q that is no shard. The nodes on them are q's
	// nodes' neighbours (Directory::neighbours)
	std::vector<int> near_shards(int q) const;
	bool near(int a, int b) const;		// b is one of near_shards(a) (and a of b's)
	uint64_t ns(double ms) const { return (uint64_t)(ms * 1e6); }

private:
	std::vector<int> domains;		// by node (set_domains)
	bool several = false;
	std::map<std::pair<int, int>, int> homes;	// by (domain, stage): homes_in
};

// G stages of P shards, N nodes (node n's home shard is n mod S), each storing c shards (Layout::set_domains),
// in domains of domain_size nodes in order (0: one domain). A replica's nodes are S in order: domains of S nodes or
// fewer put a shard's nodes in as many domains, and of a multiple of P a replica's stage in one.
Layout ring_layout(int G, int P, int N, int c, int domain_size);

// The nodes that hold the tables (Layout::holds_tables) in the order node n asks them for rows (runtime/rows.h):
// those in n's domain first, then the rest, each part round from n's place
std::vector<int> rows_order(const Layout &lay, int n);
