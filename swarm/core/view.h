// A node's view of who holds what (the design notes, section 2.1): per seat an entry, its
// generation, the node that wrote it, its members in order (the first is its primary); per node its
// storage record, which only that node writes (a newer version taken). Entries are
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
	bool is(uint32_t g, int b) const { return gen == g && by == b; }	// an entry is its (gen, by)
};

// Reconciliation (look.cpp): a seat's entry should be what its members say they do. What one member
// says, asked itself: doing the seat (or only a witness reaches it: it cannot be told, and nothing is
// done on that); out (witnesses cannot reach it either, or it answers that it does something else);
// unknown (no witness answers: the node asking may be the one cut off).
enum class Said { doing, out, unknown };

// what a look at a seat found
struct Found {
	enum What {
		same,		// the entry is what its members say
		wait,		// it cannot be told: the next look decides
		fix,		// members are out, one is doing it: `e` is to be written, by e's primary
		lost,		// no member is doing it: a candidate claims it
	} what = same;
	Entry e;		// fix: the members out left out, the first one doing the seat first
};

// The one rule of recovery, as a function of an entry and what each of its members said (said[i]:
// e.members[i]'s). The primary unknown: wait (a primary is replaced only on evidence). No member out:
// the same. Members out and one doing it: the entry without them, written by its first member (the
// primary drops copies; the first copy doing it takes over from a primary out). None doing it: lost,
// unless one is unknown.
Found assess(const Entry &e, const std::vector<Said> &said);

// what a node is to the seats: changed only by Membership::set_role
struct Role {
	enum Kind { idle, loading, joining, copy, primary } kind = idle;
	int q = -1;			// loading: the seat read; joining, copy, primary: the seat
	int held() const { return kind == copy || kind == primary ? q : -1; }	// the seat it is a member of
	bool on(int seat) const { return kind != idle && q == seat; }	// doing something for that seat
	bool operator==(const Role &o) const { return kind == o.kind && q == o.q; }
	const char *name() const;
};

struct View {
	int S = 0, N = 0;
	std::vector<Entry> seat;	// by seat
	std::vector<int> where;		// by node: the seat whose entry, last taken here, lists it; -1 none
	std::vector<std::set<int>> stores;	// by node: the seats whose shares its storage holds: its
	std::vector<uint32_t> stores_ver;	// record, written by that node only, a newer version taken

	void init(const Layout &lay);
	// e for seat q: taken if newer than the one here. True if taken.
	bool adopt(int q, const Entry &e);
	bool adopt_stored(int n, uint32_t ver, const std::set<int> &seats);	// true if taken
	std::vector<int> storers(int q) const;	// nodes whose storage holds q
	std::string describe(int q) const;	// "seat 3 gen 2 by 5 [5 1]" for logs
};

// an entry on the wire: seat, gen, by, loading, members
std::vector<char> pack_entry(int q, const Entry &e);
// false if d is not one (q, e untouched); used: the bytes it took
bool unpack_entry(const char *d, size_t len, int &q, Entry &e, size_t *used = nullptr);

// a storage record on the wire: version, count, seats
std::vector<char> pack_stored(uint32_t ver, const std::set<int> &seats);
bool unpack_stored(const char *d, size_t len, uint32_t &ver, std::set<int> &seats);

// a node's answer to a probe (MSG_PING_ACK): what it is, whether it would claim the seat asked
// about (a candidate free to claim it now), that seat's entry as it has it, and, if it is doing that
// seat, what it has of its sequences (Data::have: for another node doing the seat to compare with
// its own)
struct Answer {
	Role role;
	bool claiming = false;
	int q = -1;			// the seat asked about (-1: none, no entry)
	Entry e;
	std::vector<char> state;
};
std::vector<char> pack_answer(const Answer &a);
bool unpack_answer(const char *d, size_t len, Answer &a);
