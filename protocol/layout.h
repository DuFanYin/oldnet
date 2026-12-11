// What the protocol knows of a run (the design notes): the shards, the nodes, what each
// stores, its access switch, and the settings. No model, no addresses.
//
// A shard is (g, k): stage g of G, rank k of P; shard number q = g * P + k. Every node is always on
// a shard; with its memory empty it loads its home shard, n mod S.
#pragma once
#include <cstdint>
#include <set>
#include <string>
#include <vector>

// The defaults are those measured on 240 compute nodes, each equivalent to a Milk-V Duo 256M
// (docs/results/runtime-240-nodes.md): 224 shards of 200 MiB nodes on 100 Mbit links.
struct Settings {
	double poll_ms = 1000;		// the poll period: a node tells its record, a client polls for records
	double partial_timeout_ms = 20;	// an all-reduce's partial sum not in after this long is pulled by name
	double wait_in_ms = 500;	// ... a stage's input, a token
	double gone_ms = 4000;		// silent this long: not there. The one time that judges a fault
	int steps_kept = 16;		// decode steps: a value made is kept until the last stage is this many on
	int steps_in_flight = 16;	// ... stage 0 at most this many steps ahead of the last stage (<= steps_kept)
	int chunks_kept = 1;		// the same for a prompt's chunks
	int chunks_in_flight = 14;	// ... (one in flight for each of 224 shards' 14 stages)
	int chunk_len = 8;		// tokens in a chunk of a prompt (the nodes' memory decides, with chunks_in_flight)
	int ahead_kb = 1024;		// other shards' partial sums that came before their all-reduce: kept up to this much
	int pushers = 1;		// nodes of a shard that push what they compute (0: nobody pushes)
	double trip_ms = 20;		// a value pulled this long after it was computed: its push was lost
	double expire_s = 600;		// a request no client asked about this long is dropped
	bool state_transfer = true;	// the features that can be switched off
	bool relay = true;
	int relays = 4;			// nodes a question is also sent through, to a node not heard from
	bool guard = true;		// R9's node side: a node checks an assignment before it leaves its shard
					// (false, an experiment: it takes any)
	bool keep_far = true;		// the node that stays on a shard: the one farthest on (false, an
					// experiment: the lowest-numbered one whose record says usable)
	int checkpoint_every = 16;		// M45, M53: a checkpoint of every shard's state at the prompt's last step
					// and every this many generated tokens after it (0: no checkpoints). At
					// most steps_kept: a shard that loses all its nodes then goes on from a
					// checkpoint instead of recomputing
	int n_pre = 1;			// M46: requests a node of stage 0 has in their prompt at once
					// (0: no limit)
	// M47: its own link (each way) and the model's values a token, in bytes: how long a value takes
	// to come, so it is not pulled again while it is on its way
	double link_mbit = 100;
	int partial_bytes = 8192, hidden_bytes = 32768;
	// M47, the rows of section 11.2: a value is pushed only to nodes still there; a node reaches
	// another directly only if it heard it directly (P8: and the other said lately that it heard this
	// node), and asks one that is gone through others only every few periods (false: as before, to compare)
	bool push_there = true, relay_direct = true, relay_heard = true;
	double trip_mbit = 25;		// L: a value's bytes at this rate are added to trip_ms
	// the network's sizes and the protocol's clock
	int datagram_max = 1200;	// bytes of data a message goes as a datagram with, at most (more: TCP)
	int multicast_max = 60000;	// ... a multicast datagram has, at most (a larger partial sum goes in pieces)
	double tick_ms = 25;		// the protocol is ticked at least this often
	double load_retry_ms = 5000;	// R1: a node whose home shard could not be loaded loads it again after this long
	int ctx = 0;			// positions a node's state holds: a longer request is not taken
					// (0: no limit)
};

// a setting by its name in Settings (the plan file's "set <name> <value>"); false: no such setting,
// or a value that is not one: a number for a number (whole for a count), 1, true, on, 0, false or off
// for a switch
bool set_setting(Settings &s, const std::string &name, const std::string &value);

struct Layout {
	int G = 1, P = 1, S = 1, N = 1;
	std::vector<std::set<int>> stores;	// by node: the shards its storage holds at the start
	std::vector<int> leaf;			// by node: its access switch
	int store = 1, store_cap = 1;		// shards stored at the start, at most
	Settings set;
	// the device's times, for the simulation's made-up compute (the protocol never waits on these)
	double load_ms = 15000;		// a shard loaded from storage
	double fetch_ms = 12000;	// a shard fetched alone over a node's link

	int home(int n) const { return n % S; }
	// P1: whether node n, on shard `on`, is a giver of shard q's checkpoints (D2, docs/protocol.md): on it, or
	// storing it by the layout. A checkpoint is pulled from these alone (NodeProtocol::checkpoint_givers), a
	// client counts only the checkpoints these say they have (ClientProtocol::common_checkpoint), and a node
	// keeps a checkpoint only while it is one of them (NodeProtocol::keeps_checkpoints_of, move_to)
	bool gives_checkpoint(int n, int on, int q) const
	{
		return on == q || (n >= 0 && n < (int)stores.size() && stores[n].count(q));
	}
	int stage(int q) const { return q / P; }
	int rank(int q) const { return q % P; }
	int shard(int g, int k) const { return ((g % G + G) % G) * P + k; }
	bool first_stage(int q) const { return q / P == 0; }
	bool last_stage(int q) const { return q / P == G - 1; }
	uint64_t ns(double ms) const { return (uint64_t)(ms * 1e6); }
};

// G stages of P shards, N nodes (node n's home shard is n mod S, it stores shards
// n mod S .. + c - 1), access switches of leaf_size nodes in order (0: one switch)
Layout ring_layout(int G, int P, int N, int c, int leaf_size);

// each node under its home stage's access switch, k stages a switch in order (the emulator's placement:
// experiments/run/placement.py, leaves_of), so that a stage's multicast reaches all its nodes at the start
void stage_switches(Layout &lay, int k);

// How a request's tokens are divided into steps (the model's L2: the state depends on which
// tokens are computed alone, so the division is part of the request and a recomputation repeats it).
// The prompt's m tokens are cut into pieces of 512 (as one node would), each piece into chunks of
// at most chunk_len tokens, none of one token unless its piece is one token; then every generated
// token is a step of its own.
struct Division {
	int m = 0, chunk_len = 64;
	std::vector<int> start;		// by prompt step: the position of its first token; then m

	Division() = default;
	Division(int m_, int chunk_len_);
	int M() const { return (int)start.size() - 1; }	// the prompt's steps
	int pos(int i) const { return i < M() ? start[i] : m + (i - M()); }
	int T(int i) const { return i < M() ? start[i + 1] - start[i] : 1; }
	bool final(int i) const { return i >= M() - 1; }	// the head runs: a token comes of it
};
