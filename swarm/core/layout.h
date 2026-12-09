// What the protocol core knows of a run (the design notes): the seats and how they link, the
// nodes, where each starts, what each stores, its access switch. No model, no addresses: the
// runtime builds it from the plan (swarm/plan.h), the drill makes one up.
#pragma once
#include <cstdint>
#include <set>
#include <vector>

// Where a seat's messages go, from the roles, as seats (the node doing a seat's work is looked up
// in the view when sending). A pipeline is groups of one seat: no followers, and its last seat with
// layers sends the state to the seats with rows of the head.
struct Links {
	int P = 1, rank = 0;		// split layers: seats per group, this seat's place in its group
	int next = -1;			// the seat that gets the hidden state after this seat's layers
	std::vector<int> heads;		// the seats with rows of the head this seat sends the last state to
	std::vector<int> followers;	// seat 0 with split layers: the rest of group 0, which step the
					// sequences in the owner's order (requests, steps, ends)
	bool follower = false;		// one of seat 0's followers
	int n_heads = 0;		// the seats with rows of the head (the owner takes the best of their tokens)
	bool layers = true;		// the seat holds layers (a pipeline's head-only seats do not)
	bool head = false;		// the seat holds rows of the head
};

struct Layout {
	int S = 0;			// seats
	int P = 1;			// seats per split group (1: a pipeline)
	int N = 0;			// nodes
	std::vector<Links> links;	// by seat
	std::vector<int> start;		// by node: the seat it starts in, -1 idle (a spare)
	std::vector<std::set<int>> stores;	// by node: the seats whose shares its storage holds
	std::vector<int> leaf;		// by node: its access switch
	int store = 1;			// shares a node stores at the start (its seat's and the next ones)
	int store_cap = 1;		// shares a node's storage holds at most
	bool multicast = true;		// a split group's partial sums by multicast when it can
	int target = 1;			// hot copies a seat should have
	double beat_ms = 100;		// a heartbeat every this many ms
	// the device's times, for the drill's made-up compute (the core waits on what nodes say they
	// do, never on these)
	double load_ms = 15000;		// a node reads a share from its storage (Duo 256M: its CPU repacks the experts)
	double netcopy_ms = 12000;	// a share copied alone over a node's link (about 150 MiB on 100 Mbit)

	bool survival() const { return target > 1 || store > 1; }	// copies or stored shares
	int G() const { return S / P; }
	int leaves() const			// access switches
	{
		int m = 0;
		for (int l : leaf)
			m = l > m ? l : m;
		return m + 1;
	}
	int group(int q) const { return q / P; }
	int rank(int q) const { return q % P; }
	bool last_group(int q) const { return group(q) + 1 == G(); }
	// the seats seat q waits on: the one that passes it the hidden state (or the owner's seat, for
	// the rest of group 0); for the owner's seat, the seats with rows of the head (their tokens)
	std::vector<int> sources(int q) const;
	uint64_t beat_ns() const { return (uint64_t)(beat_ms * 1e6); }
};

// A layout of split layers made up for the drill and tests: G groups of P seats, R nodes per seat
// at the start (node k * S + q is copy k of seat q), then `spares` idle nodes; node i stores the
// shares of seats i mod S .. + c - 1; nodes on access switches of leaf_size in order (0: one switch)
Layout split_layout(int G, int P, int R, int spares, int c, int leaf_size);
