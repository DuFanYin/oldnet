// What the protocol core knows of a run (the design notes): the seats, the nodes, what each
// stores, its access switch, and the settings. No model, no addresses.
//
// A seat is (g, k): group g of G, rank k of P; seat number q = g * P + k. Every node is always on
// a seat; with its memory empty it reads its home seat, n mod S.
#pragma once
#include <cstdint>
#include <set>
#include <string>
#include <vector>

// The defaults are those measured at the Duo's scale (docs/results/duo-scale.md): 224 seats of
// 200 MiB nodes on 100 Mbit links.
struct Settings {
	double ask_ms = 1000;		// the ask period: a node tells its record, a client asks for records
	double wait_part_ms = 20;	// a sync's part not in after this long is asked for by name
	double wait_in_ms = 500;	// ... a group's input, a token
	double gone_ms = 4000;		// silent this long: not there. The one time that judges a fault
	int K = 16, W = 16;		// decode steps: values kept, steps in flight (W <= K)
	int K_seg = 1, W_seg = 14;	// a prompt's segments (W_seg: one in flight for each group of the Duo's 14)
	int seg_len = 8;		// tokens in a segment of a prompt (the nodes' memory decides, with W_seg)
	int ahead_kb = 1024;		// other seats' parts that came before their sync: kept up to this much
	int pushers = 1;		// nodes of a seat that push what they compute (0: nobody pushes)
	double trip_ms = 20;		// a value asked for this long after it was computed: its push was lost
	double expire_s = 600;		// a conversation no client asked about this long is dropped
	bool snapshot = true;		// the layers that can be switched off
	bool relay = true;
	int relays = 4;			// nodes a question is also sent through, to a node not heard from
	bool guard = true;		// R9's node side: a node checks an assignment before it leaves its seat
					// (false, an experiment: it takes any)
	bool keep_far = true;		// the node that stays on a seat: the one farthest on (false, an
					// experiment: the lowest-numbered one whose record says usable)
	int save_every = 16;		// M45, M53: a save of every seat's state at the prompt's last step
					// and every this many generated tokens after it (0: no saves). At
					// most K: a seat that loses all its nodes then goes on from a save
					// instead of starting over
	int n_pre = 1;			// M46: conversations a node of group 0 has in their prompt at once
					// (0: no limit)
	// M47: its own link (each way) and the model's values a token, in bytes: how long a value takes
	// to come, so it is not asked for again while it is on its way
	double link_mbit = 100;
	int part_bytes = 8192, hidden_bytes = 32768;
	// M47, the rows of section 11.2: a value is pushed only to nodes still there; a node reaches
	// another directly only if it heard it directly, and asks one that is gone through others only
	// every few periods (false: as before, to compare)
	bool push_there = true, relay_direct = true;
	double trip_mbit = 25;		// L: a value's bytes at this rate are added to trip_ms
	// the network's sizes and the core's clock
	int datagram_max = 1200;	// bytes of data a message goes as a datagram with, at most (more: TCP)
	int multicast_max = 60000;	// ... a part is multicast with, at most (more: sent to each node)
	double tick_ms = 25;		// the core is ticked at least this often
	int ctx = 0;			// positions a node's state holds: a longer conversation is not taken
					// (0: no limit)
};

// a setting by its name in Settings (the plan file's "set <name> <value>"); false: no such setting,
// or a value that is not one: a number for a number (whole for a count), 1, true, on, 0, false or off
// for a switch
bool set_setting(Settings &s, const std::string &name, const std::string &value);

struct Layout {
	int G = 1, P = 1, S = 1, N = 1;
	std::vector<std::set<int>> stores;	// by node: the seats whose shares its storage holds at the start
	std::vector<int> leaf;			// by node: its access switch
	int store = 1, store_cap = 1;		// shares stored at the start, at most
	Settings set;
	// the device's times, for the drill's made-up compute (the core never waits on these)
	double load_ms = 15000;		// a share read from storage
	double netcopy_ms = 12000;	// a share copied alone over a node's link

	int home(int n) const { return n % S; }
	int group(int q) const { return q / P; }
	int rank(int q) const { return q % P; }
	int seat(int g, int k) const { return ((g % G + G) % G) * P + k; }
	bool first_group(int q) const { return q / P == 0; }
	bool last_group(int q) const { return q / P == G - 1; }
	uint64_t ns(double ms) const { return (uint64_t)(ms * 1e6); }
};

// G groups of P seats, N nodes (node n's home seat is n mod S, it stores the shares of seats
// n mod S .. + c - 1), access switches of leaf_size nodes in order (0: one switch)
Layout ring_layout(int G, int P, int N, int c, int leaf_size);

// How a conversation's tokens are divided into steps (the model's L2: the state depends on which
// tokens are computed alone, so the division is part of the request and a start-over repeats it).
// The prompt's m tokens are cut into pieces of 512 (as one node would), each piece into segments of
// at most L tokens, none of one token unless its piece is one token; then every generated token is
// a step of its own.
struct Division {
	int m = 0, L = 64;
	std::vector<int> start;		// by prompt step: the position of its first token; then m

	Division() = default;
	Division(int m_, int L_);
	int M() const { return (int)start.size() - 1; }	// the prompt's steps
	int pos(int i) const { return i < M() ? start[i] : m + (i - M()); }
	int T(int i) const { return i < M() ? start[i + 1] - start[i] : 1; }
	bool final(int i) const { return i >= M() - 1; }	// the head runs: a token comes of it
};
