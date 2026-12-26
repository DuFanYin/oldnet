// Where a value comes from: what a node's record says of a name (it holds it, it is to make it, soon or later), a
// name's candidates and whom of them it is asked of now, and by which names an owner's needs are asked (a sum of a node
// that holds it, or its parts added here). All of it is read of what is heard of the others (Peers) and of the graph;
// why a value is needed is its owner's to say (Owner), and how it is asked, a window at a time, is the fetch's.
// It keeps nothing itself: what is kept from one settling to the next is with the owner (Wanted, Fetch) or with the ask
// (Asked), and made anew here when what it was made by is other.
#pragma once
#include <array>
#include <cstdint>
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

// What a node says of a value, by its record: that it holds it; or that it is to make it, soon or later, where asks are kept
// (Switches::asks_kept: an ask can wait at such a node)
enum class Says : uint8_t { nothing, makes, makes_soon, holds };

// An all-reduce whose sum a run lacks, as it asks for it (Sources::reduce): the sum, and the parts it is added of here; in
// slices, the sum's slice its shard's rank adds, that rank's slice of every other shard's part, and the sum's other slices.
// Of each whether the node holds it; and of the sum and each part it lacks what the nodes that answer say of it at most,
// with one of them that says so. So what is heard of a node is looked at for the one part it may give and for the sum, and
// a value that comes for its own place: however many parts there are
struct Reduce {
	struct Value {
		Name name;
		bool held = false;
		Says most = Says::nothing;	// (of one lacked: of one held it is as it was)
		int32_t by = -1;		// ... the node that says it
	};
	bool over = false;		// it holds the whole sum: it wants nothing of it, and nothing else here is kept up
	Value sum;
	std::vector<Value> parts;	// at the head's first those its shard gathers, which are of its own part
	uint32_t gathers = 0;		// ... so many
	bool gathered = false;		// it holds its own part: it wants none of them
	std::vector<Value> slices;	// the sum's others, in slices
	std::vector<std::pair<int32_t, uint32_t>> of_shard;	// the parts' places by their shard, ascending
	std::array<uint32_t, 4> lacked = {};	// by Says: of how many of the parts it wants that is what is said at most
	// By what it asks for the sum now (Sources::way): for nothing; for the sum; for the parts; for both, the sum lazily
	// (Want::lazy) or not
	enum class Way : uint8_t { none, sum, parts, parts_then_sum, both } way = Way::none;
	// its places in a group of what is wanted (Fetch::groups): the parts, the sum, the sum's other slices
	size_t places() const { return parts.size() + 1 + slices.size(); }
	bool wants_part(size_t i) const { return !parts[i].held && !(i < gathers && gathered); }
};

// The names each need is asked by (Sources::say_wants), kept from one settling to the next; the names themselves are the
// owner's Fetch's, a group a need (Fetch::groups). Which needs there are follows from the owner's own state and the
// process's: other than it was, they are laid out anew (the owner says so). What a need is asked by follows besides from
// which values are held, which are coming, and what is heard of the nodes that may give them (a sum comes of a node that
// holds it, or of its parts): an all-reduce is kept value by value (Reduce); any other need, a name or a few, is made anew
// when one of those it reads is other
struct Wanted {
	struct Routed {
		Need need;
		std::optional<Reduce> reduce;	// round: the all-reduce
		// Whether what holds the owner up by this need is gone (Sources::gone, as the owner reads it: RunExchange::stuck),
		// as last judged, of the wants each (Judged): a want is judged anew when it is other, when the ask of it began or is
		// no more (Fetch::lacked), or when one of the nodes it was judged by is heard or turns (Judged::by)
		bool judged = false;	// ... every want is as last judged, and gone is of them
		bool gone = false;
		static constexpr int32_t any = -1, none = -2;
		struct Judged {
			bool fresh = false;	// it is as last judged
			bool gone = false;
			// the candidate whose word kept it from being gone (any other's cannot make it gone while that one's
			// stands); any, every candidate's (it was gone, or it is not by all they said together); none, no node's
			// (it is not lacked yet, or holds nothing up)
			int32_t by = none;
		};
		std::vector<Judged> of;		// by place (Fetch::groups)
		void judge_anew() { judged = false, of.clear(); }
	};
	std::vector<Routed> needs;
	uint64_t by = 0;	// Owner::asked_serial, as what is said of the all-reduces' values was read
};

// Of whom a value it lacks is asked now, by what is heard of its candidates (a.xs, a.own: set here), by where its ask
// was left and by which of them this turn is through with (Asked::passed): one that gives it, else one that is to make
// it, else the next in turn (Sources::pick). turn: which of several alike, by the asker's place (place())
struct Whom {
	int32_t x = -1;		// the node (-1: none to ask now, or in this turn any more)
	bool taken = false;	// ... gives it: it holds it
	bool with_maker = false;	// ... is to make it: the ask is left with it
	bool operator==(const Whom &) const = default;
};

// Made as it is used, of the node as it is then (here: its time, its shard, whether it holds the coordinator's role)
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

	// ---- by which names an owner's needs are asked
	// What a lane's run wants is said to its owner's Fetch as it is other than it was (Wanted). anew: which needs there are
	// may be other; held, coming: the names whose being held changed, and of which pieces began to come or come no more,
	// since the time before; heard: the nodes of which what is heard changed
	void say_wants(Owner &o, Wanted &w, bool anew, const std::vector<Name> &held, const std::vector<Name> &coming, const std::vector<Peers::Changed> &heard) const;
	std::vector<Want> wants(const Owner &o) const;	// ... as things are, nothing kept
	// The names a need is asked by, but an all-reduce's; and what it reads for it: whether n is held, or coming; what is
	// heard of node x
	std::vector<Want> routes(const Owner &o, const Need &g) const;
	bool reads_value(const Need &g, const Name &n) const;
	bool reads_node(const Need &g, int32_t x) const;
	void want(const Owner &o, std::vector<Want> &out, const Name &n, int32_t hint = -1) const;
	// an all-reduce it takes part in, as things are; and kept up: a value's being held changed, what is heard of node x did
	Reduce reduce(const Owner &o, const Round &a) const;
	void parts_wanted(Reduce &r, const Reading &rd) const;
	bool held_other(const Owner &o, const Round &a, Reduce &r, const Name &n, std::vector<size_t> &places) const;
	bool heard_other(Reduce &r, const Round &a, int32_t x, const Reading &rd) const;
	Reduce::Way way(const Owner &o, const Reduce &r) const;
	std::optional<Want> want_at(const Reduce &r, size_t place, HoldsUp up) const;

	// ---- what a node's record says of a name (e: its entry; rd: how its record says of the name's owner)
	// what x says of n: a node by its record (Graph), a requester its request and the tokens it collected
	std::pair<int, int32_t> gives(int32_t x, const Entry &e, const Name &n, const Reading &rd) const;
	bool holds(int32_t x, const Entry &e, const Name &n, const Reading &rd) const;
	bool makes(int32_t x, const Entry &e, const Name &n, const Reading &rd, bool soon = false) const;
	Maker maker(int32_t x, const Entry &e, const Name &n, const Reading &rd) const;
	// ... if it answers; of a sum only whether it holds it (nobody waits for another to add one)
	Says says(int32_t x, const Name &n, const Reading &rd) const;
	void most_said(Reduce::Value &v, const Reading &rd) const;	// of its candidates, through the first that holds it
	bool said_other(Reduce::Value &v, int32_t x, const Reading &rd) const;	// x is one: what is said at most is other for it
	// Through which step node x says the log of this node's stage is put, of what its nodes log alike (LogTo::shared, of
	// the lane's admission; NONE: it says nothing of the lane now, does not answer, or is not on the stage); log_heard:
	// the most the stage's nodes say (NONE: none says, or it is on no shard). What they say now, not the most one ever
	// said: a step no node of the stage holds is not filled, it is made (Lane::fill)
	int32_t log_said(int32_t x, const Reading &rd) const;
	int32_t log_heard(const Reading &rd) const;
	// A name wanted is gone: every candidate of it that is believed (not taken as absent) answered since the node's
	// stamp `since` (Asked::lacked_stamp: it said so after it heard a datagram sent after the name was lacked), of the
	// lane's admission and in the attempt the lane is told, that it holds it not and is not yet to make it
	// (Graph::to_make: by what it says alone). Not gone while the shard that makes it
	// has no believed node on it and the start gives it again (Graph::after_start): a node sent there does.
	// by: the candidate that says it is not gone, the first of them (Wanted::Routed::any: it turns on every candidate)
	bool gone(const Want &w, const Reading &rd, uint64_t since, int32_t *by = nullptr) const;

	// ---- of whom
	std::vector<int32_t> candidates(const Want &w, const Reading &rd) const;
	// The candidates are the name's table in the graph (and a token's requester, which is on no table): no node is
	// added to it, so each comes once and in its order (Graph::candidates). A node of the table is one: not itself, and
	// a requester once heard. (One wanted to fill its stage's log: of the stage's table, whatever the name's)
	bool of_table(const Want &w, const Reading &rd) const;
	bool candidate(int32_t x) const { return x >= 0 && x != id && (layout.is_node(x) || peers.ev.heard_of(x)); }
	// some candidate is one f says true of, each looked at in candidates' order (of the table itself, none copied)
	template <class F> bool any_candidate(const Want &w, const Reading &rd, F &&f) const;
	bool is_candidate(const Want &w, const Reading &rd, int32_t x) const;	// x is one of them
	// ... it does not answer, and is its counterpart for it takes others as absent: by the roster it would be another
	bool stands_in(int32_t own, const Name &n) const;
	// What candidate x is to a name, as it is heard now (Asked::Known): the one judgment by which it is asked (pick), and
	// by which those that hold what a storage holds are counted (WeightsExchange::say_wants)
	Asked::Known known(int32_t x, const Name &n, const Reading &rd) const;
	// The one of the candidates a.xs (known: what each is) that is asked now, found by going through them once
	Whom pick(const Want &w, const Asked &a, const std::vector<Asked::Known> &known, const Reading &rd, uint32_t turn) const;
	Maker to_make(const Asked::Known &k, const Asked &a, const Reading &rd) const;
	bool own_makes_soon(const Want &w, const Asked &a, const Reading &rd) const;
	// asked_serial: counts the changes of what the candidates kept with an owner's asks were made by, of the owner's own
	// and the process's (of no lane: none is kept)
	Whom whom(const Want &w, Asked &a, const Reading &rd, uint32_t turn, uint64_t asked_serial) const;
	Whom whom_anew(const Want &w, Asked &a, const Reading &rd, uint32_t turn) const;	// ... by the evidence as it is, nothing kept
	uint32_t place() const;	// its place among its stage's nodes: whom of several alike it asks
	// a value n came, or was made here: what was made with it and is asked for (in) is late a moment after
	void expect_made_with(Fetch &in, const Name &n) const;
};

}	// namespace protocol
