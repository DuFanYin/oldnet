// A node's view of who holds what (the design notes, section 2.1): per seat an entry, its
// generation, the node that wrote it, its members in order (the first is its primary). Entries are
// ordered by (gen, by): any change writes gen + 1 with by = the writer, and a node takes an entry
// that is greater than the one it has. No votes, no deaths in the view: two writers of the same
// generation are settled by the order, and the one that loses steps down (demotion). Pure logic.
#pragma once
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "swarm/core/layout.h"

struct Entry {
	uint32_t gen = 1;
	int by = -1;			// the node that wrote it (-1: the layout)
	bool loading = false;		// its one member claimed it and is reading its share
	std::vector<int> members;	// in order: the first is the primary

	int primary() const { return members.empty() ? -1 : members[0]; }
	bool has(int n) const;
	bool operator==(const Entry &o) const;
	// the order of entries of one seat: generation, then writer
	bool newer_than(const Entry &o) const { return gen != o.gen ? gen > o.gen : by > o.by; }
};

struct View {
	int S = 0, N = 0;
	std::vector<Entry> seat;	// by seat
	std::vector<int> where;		// by node: the seat whose entry, last taken here, lists it; -1 none
	std::vector<std::set<int>> stores;	// by node: the seats whose shares its storage holds

	void init(const Layout &lay);
	// e for seat q: taken if newer than the one here. True if taken.
	bool adopt(int q, const Entry &e);
	std::vector<int> storers(int q) const;	// nodes whose storage holds q
	std::string describe(int q) const;	// "seat 3 gen 2 by 5 [5 1]" for logs
};

// an entry on the wire: seat, gen, by, loading, members
std::vector<char> pack_entry(int q, const Entry &e);
// false if d is not one (q, e untouched); used: the bytes it took
bool unpack_entry(const char *d, size_t len, int &q, Entry &e, size_t *used = nullptr);
