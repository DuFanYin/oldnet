// What the protocol knows of a run: the shards, the nodes, what each stores, its access switch, and the
// settings. No model, no addresses.
//
// A shard is (g, k): stage g of G, rank k of P; shard number q = g * P + k. Every node is always on
// a shard; with its memory empty it loads its home shard, n mod S.
#pragma once
#include <cstdint>
#include <set>
#include <vector>

#include "protocol/settings.h"

struct Layout {
	int G = 1, P = 1, S = 1, N = 1;
	std::vector<std::set<int>> stores;	// by node: the shards its storage holds at the start
	std::vector<int> leaf;			// by node: its access switch
	int store = 1, store_cap = 1;		// shards stored at the start, at most
	Settings set;

	int home(int n) const { return n % S; }
	// whether node n, on shard `on`, is a giver of shard q's checkpoints (D2, docs/protocol.md): on it, or
	// storing it by the layout. A node pulls a checkpoint from the givers its directory has, and those its
	// client told it of (NodeProtocol::checkpoint_holders). Without holders_give (Settings) a client counts only
	// the checkpoints these say they have (ClientProtocol::common_checkpoint), and a node keeps a checkpoint only
	// while it is one of them (NodeProtocol::keeps_checkpoints_of, move_to)
	bool gives_checkpoint(int n, int on, int q) const
	{
		return on == q || (n >= 0 && n < (int)stores.size() && stores[n].count(q));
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
};

// G stages of P shards, N nodes (node n's home shard is n mod S, it stores shards
// n mod S .. + c - 1), access switches of leaf_size nodes in order (0: one switch)
Layout ring_layout(int G, int P, int N, int c, int leaf_size);

// each node under its home stage's access switch, k stages a switch in order (the emulator's placement:
// experiments/run/placement.py, leaves_of), so that a stage's multicast reaches all its nodes at the start
void stage_switches(Layout &lay, int k);
