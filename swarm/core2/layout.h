// What the protocol core knows of a run (the design notes): the seats, the nodes, what each
// stores, its access switch, and the settings (section 13.5). No model, no addresses.
//
// A seat is (g, k): group g of G, rank k of P; seat number q = g * P + k. Every node is always on
// a seat; with its memory empty it reads its home seat, n mod S.
#pragma once
#include <cstdint>
#include <set>
#include <vector>

struct Settings {
	double ask_ms = 1000;		// the ask period: a node tells its record, a client asks for records
	double wait_part_ms = 50;	// a sync's part not in after this long is asked for by name
	double wait_in_ms = 500;	// ... a group's input, a token
	double gone_ms = 4000;		// silent this long: not there. The one time that judges a fault
	int K = 16, W = 16;		// decode steps: values kept, steps in flight (W <= K)
	int K_seg = 1, W_seg = 1;	// a prompt's segments
	int seg_len = 64;		// tokens in a segment of a prompt (the nodes' memory decides)
	int pushers = 1;		// nodes of a seat that push what they compute (0: nobody pushes)
	double trip_ms = 20;		// a value asked for this long after it was computed: its push was lost
	double expire_s = 600;		// a conversation no client asked about this long is dropped
	bool snapshot = true;		// the layers that can be switched off
	bool relay = true;
	int relays = 4;			// nodes a question is also sent through, to a node not heard from
	bool guard = true;
};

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
