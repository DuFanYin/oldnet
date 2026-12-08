// A node's view of who holds what (docs/survival.md, The view): per seat (a split
// group's rank: what one node of the plan without copies holds) a generation, its members in order
// (the first is its primary), its voters (who decide its next generation) and the nodes its changes
// declared dead; per node its seat, what its storage holds, its incarnation and the incarnation
// declared dead. Every node starts from the plan; a change is voted on by the seat's voters
// (membership.cpp) and announced (MSG_VIEW) to the nodes the seat concerns (interest()), which adopt it
// if its generation is higher. Pure logic: no I/O.
#pragma once
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "swarm/plan.h"

constexpr size_t GONE_KEPT = 16;	// deaths an entry carries (the last ones)

struct Entry {
	uint32_t gen = 1;
	int by = -1;			// the node that proposed it (-1: the plan)
	bool loading = false;		// its one member claimed it and is reading its share from storage
	std::vector<int> members;	// in order: the first is the primary
	std::vector<int> acc;		// the voters on the next generation (section 5)
	std::vector<std::pair<int, uint32_t>> gone;	// (node, incarnation) its changes declared dead

	int primary() const { return members.empty() ? -1 : members[0]; }
	bool has(int n) const;
	bool operator==(const Entry &o) const;
};

struct View {
	int S = 0, P = 1, G = 0, N = 0;	// seats, seats per group, groups, nodes
	std::vector<Entry> seat;	// by seat
	std::vector<int> where;		// by node: its seat, -1 none (idle, dead)
	std::vector<std::set<int>> stores;	// by node: the seats whose shares its storage holds
	std::vector<uint32_t> inc;	// by node: its incarnation as known here (from 1)
	std::vector<uint32_t> dead_inc;	// by node: the incarnation declared dead (0: none)
	std::vector<int> leaf;		// by node: its access switch
	int leaves = 1;
	int store_cap = 1;		// shares a node's storage holds at most
	int W = 3;			// voters per seat

	void init(const Plan &plan);

	// e for seat q: adopted if its generation is higher; the deaths it carries are marked. True if adopted.
	bool adopt(int q, const Entry &e);
	bool dead(int n) const { return n < 0 || n >= N || dead_inc[n] >= inc[n]; }
	void declare_dead(int n, uint32_t at);	// incarnation `at` of node n is dead
	bool revive(int n, uint32_t at);		// node n is back as incarnation `at`: true if news

	int group(int q) const { return q / P; }
	int rank(int q) const { return q % P; }
	int up(int q) const { return group(q) > 0 ? q - P : -1; }		// the seat passing to q
	int down(int q) const { return group(q) + 1 < G ? q + P : -1; }	// the seat q passes to
	bool last_group(int q) const { return group(q) + 1 == G; }
	std::vector<int> peers(int q) const;		// the other seats of q's group
	std::vector<int> storers(int q) const;		// nodes alive whose storage holds q
	std::vector<int> alive_members(int q) const;

	// the voters of seat q's next entry: keep (those alive, in order), then nodes alive and not in
	// avoid, off the access switches with the fewest voters so far (preferring the ones no member is
	// on), the k-th of a switch's nodes for k = q, until there are W
	std::vector<int> pick_voters(int q, const std::vector<int> &keep, const std::set<int> &avoid) const;

	// the nodes seat q concerns (section 4): the members of every seat that sends to q or gets
	// from it, its voters, and the nodes storing q; alive, without self
	std::vector<int> interest(int q, int self = -1) const;

	std::string describe(int q) const;		// "seat 3 gen 2 [5 1x]" for logs
};

// a VIEW message's data: seat and entry
std::vector<char> pack_entry(int q, const Entry &e);
// false if d is not one (q, e untouched); used: the bytes it took
bool unpack_entry(const char *d, size_t len, int &q, Entry &e, size_t *used = nullptr);
inline bool unpack_entry(const std::vector<char> &d, int &q, Entry &e)
{
	return unpack_entry(d.data(), d.size(), q, e);
}
