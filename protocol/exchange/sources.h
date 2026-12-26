// Where a value comes from: what a node's record says of a name (it holds it, it is to make it, soon or later), a
// name's candidates and whom of them it is asked of now, and by which names an owner's needs are asked (a sum of a node
// that holds it, or its parts added here). All of it is read of what is heard of the others (Peers) and of the graph;
// why a value is needed is its owner's to say (Owner), and how it is asked, a window at a time, is the fetch's.
// It keeps nothing itself: what is kept from one settling to the next is with the owner (Wanted, Fetch) or with the ask
// (Asked), and made anew here when what it was made by is other.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/evidence/peers.h"
#include "protocol/exchange/fetch.h"
#include "protocol/exchange/owner.h"
#include "protocol/io/network.h"

namespace protocol {

// An all-reduce whose sum a run lacks, as it asks for it (Sources::reduce): the sum, and the parts it is added of here; in
// slices, the sum's slice its shard's rank adds, that rank's slice of every other shard's part, and the sum's other slices.
// Of each whether the node holds it: what it wants of an all-reduce goes by that alone (Sources::want_at), so a value that
// comes is looked at for its own place, however many parts there are
struct Reduce {
	struct Value {
		Name name;
		bool held = false;
	};
	bool over = false;		// it holds the whole sum: it wants nothing of it, and nothing else here is kept up
	Value sum;
	std::vector<Value> parts;	// at the head's first those its shard gathers, which are of its own part
	uint32_t gathers = 0;		// ... so many
	bool gathered = false;		// it holds its own part: it wants none of them
	std::vector<Value> slices;	// the sum's others, in slices
	std::vector<std::pair<int32_t, uint32_t>> of_shard;	// the parts' places by their shard, ascending
	// its places in a group of what is wanted (Fetch::groups): the parts, the sum, the sum's other slices
	size_t places() const { return parts.size() + 1 + slices.size(); }
	bool wants_part(size_t i) const { return !parts[i].held && !(i < gathers && gathered); }
};

// The names each need is asked by (Sources::say_wants), kept from one settling to the next; the names themselves are the
// owner's Fetch's, a group a need (Fetch::groups). Which needs there are follows from the owner's own state and the
// process's: other than it was, they are laid out anew (the owner says so). What a need is asked by follows besides from
// which values are held and which are coming: an all-reduce is kept value by value (Reduce); any other need, a name or a
// few, is made anew when one of the values it reads is other
struct Wanted {
	struct Routed {
		Need need;
		std::optional<Reduce> reduce;	// round: the all-reduce
	};
	std::vector<Routed> needs;
};

// Of whom a value it lacks is asked now (Sources::whom), by what is heard of its candidates, by where its ask was left and by
// which of them this turn is through with (Asked::passed): one that gives it, else one that is to make it, else the next in
// turn. turn: which of several alike, by the asker's place (place()); far: Owner::far. Its counterpart is set (Asked::own)
struct Whom {
	int32_t x = -1;		// the node (-1: none to ask now, or in this turn any more)
	bool taken = false;	// ... gives it: it holds it
	Maker maker = Maker::no;	// ... is to make it, and the ask is left with it: what it is to the value (no: it is not)
	bool operator==(const Whom &) const = default;
};

// Made as it is used, of the node as it is then (here: its time, its shard, whether it holds the coordinator's role;
// asks: what it asks for, an owner of its each)
struct Sources {
	const int id;
	const Layout &layout;
	const Terms &terms;	// the group's
	const Switches &switches;
	const Timing &times;
	const bool verify;
	const Graph &graph;
	const Peers &peers;
	NodeNetwork &net;	// (its log)
	const Here here;
	const uint64_t now;	// (here.now)
	const std::vector<const Fetch *> asks = {};

	// ---- by which names an owner's needs are asked
	// What a lane's run wants is said to its owner's Fetch as it is other than it was (Wanted). anew: which needs there are
	// may be other; held, coming: the names whose being held changed, and of which pieces began to come or come no more,
	// since the time before
	void say_wants(Owner &o, Wanted &w, bool anew, const std::vector<Name> &held, const std::vector<Name> &coming) const;
	std::vector<Want> wants(const Owner &o) const;	// ... as things are, nothing kept
	// The names a need is asked by, but an all-reduce's; and what it reads for it: whether n is held, or coming
	std::vector<Want> routes(const Owner &o, const Need &g) const;
	bool reads_value(const Need &g, const Name &n) const;
	void want(const Owner &o, std::vector<Want> &out, const Name &n, int32_t hint = -1) const;
	// an all-reduce it takes part in, as things are; and kept up: a value's being held changed
	Reduce reduce(const Owner &o, const Round &a) const;
	bool held_other(const Owner &o, const Round &a, Reduce &r, const Name &n, std::vector<size_t> &places) const;
	std::optional<Want> want_at(const Reduce &r, size_t place, HoldsUp up) const;

	// ---- what a node's record says of a name (e: its entry; rd: how its record says of the name's owner)
	// what x says of n: a node by its record (Graph), a requester its request and the tokens it collected
	bool holds(int32_t x, const Entry &e, const Name &n, const Reading &rd) const;
	bool makes(int32_t x, const Entry &e, const Name &n, const Reading &rd, bool soon = false) const;
	Maker maker(int32_t x, const Entry &e, const Name &n, const Reading &rd) const;
	// How far node x says its log is, put to the order of its stage's (Far): by the record holds reads, of the stage that
	// one reads it of (Graph::logs_stage), so that who holds a step's values by the order is who holds them by its record
	void log_says(Far &far, int32_t x, const Reading &rd) const;
	// ---- of whom
	std::vector<int32_t> candidates(const Want &w, const Reading &rd) const;
	// The candidates are the name's table in the graph (and a token's requester, which is on no table): no node is
	// added to it, so each comes once and in its order (Graph::candidates). A node of the table is one: not itself, and
	// a requester once heard. (One wanted to fill its stage's log: of the stage's table, whatever the name's)
	bool of_table(const Want &w, const Reading &rd) const;
	bool candidate(int32_t x) const { return x >= 0 && x != id && (layout.is_node(x) || peers.ev.heard_of(x)); }
	// Its counterpart for a value (Graph::counterpart; -1: none, or it is on no shard), among the nodes that are there:
	// each on the shard its entry in the roster says (Graph::on), but those this node takes as gone. A forecast, as
	// the roster is no evidence: it says whom to ask first, and a node asked that does not give is passed as any other
	int32_t counterpart(const Name &n) const;
	// ... it does not answer, and is its counterpart for it takes others as gone: by the roster it would be another
	bool stands_in(int32_t own, const Name &n) const;
	Maker to_make(int32_t x, const Name &n, const Asked &a, const Reading &rd) const;
	bool own_makes_soon(const Want &w, const Asked &a, const Reading &rd) const;
	Whom whom(const Want &w, Asked &a, const Reading &rd, uint32_t turn, const Far *far) const;
	// one that holds the value and that this turn is not through with, not the node asked last nor its counterpart (-1: none)
	int32_t giver(const Want &w, const Asked &a, const Reading &rd, uint32_t turn, const Far *far) const;
	Whom left_with(const Want &w, const Asked &a, const Reading &rd, uint32_t turn, const Far *far) const;
	std::map<int32_t, int> in_bulk(const Want &w) const;
	Classified least_asked(const Want &w, const Choice &c, uint32_t turn) const;
	uint32_t place() const;	// its place among its stage's nodes: whom of several alike it asks
	// a value n came, or was made here: what was made with it and is asked for (in) is late a moment after
	void expect_made_with(Fetch &in, const Name &n) const;
};

}	// namespace protocol
