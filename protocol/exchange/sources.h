// Where a value comes from: what a node's record says of a name (it holds it, it is to make it, soon or later), a
// name's candidates and whom of them it is asked of now, and by which names an owner's needs are asked (a sum of a node
// that holds it, or its parts added here). All of it is read of what is heard of the others (Peers) and of the graph;
// why a value is needed is its owner's to say (Owner), and how it is asked, a window at a time, is the fetch's.
// It keeps nothing itself: what is kept from one settling to the next is with the owner (Wanted) or with the ask
// (Asked), and made anew here when what it was made by is other.
#pragma once
#include <cstdint>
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

// The names each need is asked by (routes), kept from one settling to the next. Which needs there are follows from
// the owner's own state and the process's: other than it was, they are laid out anew (the owner says so). What a need
// is asked by follows besides from which values are held, which are coming, and what is heard of the nodes that may
// give them (a sum comes of a node that holds it, or of its parts): it is made anew when one of those it reads is
// other (Sources::wants_kept), and only then
struct Wanted {
	struct Routed {
		Need need;
		std::vector<Want> wants;	// as last made
		bool stale = true;		// ... to be made anew
		// Whether what holds the owner up by this need is gone (Sources::gone, as the owner reads it: RunExchange::stuck),
		// as last judged, of the wants each (Judged): a want is judged anew when the ask of it began or is no more
		// (Fetch::lacked), or when one of the nodes it was judged by is heard or turns (Judged::by); one that stays
		// when the wants are made anew keeps what was judged of it (wants_kept)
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
		std::vector<Judged> of;		// by want
	};
	std::vector<Routed> needs;
	std::vector<Want> all;		// the needs' wants one after another, each name once
	bool same = false;		// ... as it was the time before (wants_kept)
};

// Of whom a value it lacks is asked now, by what is heard of its candidates (a.xs, a.own: set here) and by where its
// ask was left: one that gives it (giver), else one that is to make it (maker_to_ask), else the next in turn. turn:
// its place (place())
struct Whom {
	int32_t x = -1;		// the node (-1: none to ask now)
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
	std::vector<Want> wants(const Owner &o) const;
	std::vector<Want> list_wants(const Owner &o) const;
	std::vector<Want> routes(const Owner &o, const Need &g) const;
	bool reads_value(const Need &g, const Name &n) const;	// whether n is held, or coming
	bool reads_node(const Need &g, int32_t x) const;	// what is heard of node x
	// anew: which needs there are may be other; held, coming: the names whose being held changed, and of which pieces
	// began to come or come no more, since the time before; heard: the nodes of which what is heard changed
	const std::vector<Want> &wants_kept(const Owner &o, Wanted &w, bool anew, const std::vector<Name> &held, const std::vector<Name> &coming,
					    const std::vector<Peers::Changed> &heard) const;
	void want(const Owner &o, std::vector<Want> &out, const Name &n, int32_t hint = -1) const;
	void want_sum(const Owner &o, std::vector<Want> &out, const Name &sum, const std::vector<Name> &parts) const;
	void want_round(const Owner &o, std::vector<Want> &out, const Round &a) const;
	void want_slices(const Owner &o, std::vector<Want> &out, const Round &a) const;	// all-reduces in slices (Terms::allreduce_slices)

	// ---- what a node's record says of a name (e: its entry; rd: how its record says of the name's owner)
	// what x says of n: a node by its record (Graph), a requester its request and the tokens it collected
	std::pair<int, int32_t> gives(int32_t x, const Entry &e, const Name &n, const Reading &rd) const;
	bool holds(int32_t x, const Entry &e, const Name &n, const Reading &rd) const;
	bool makes(int32_t x, const Entry &e, const Name &n, const Reading &rd, bool soon = false) const;
	int maker(int32_t x, const Entry &e, const Name &n, const Reading &rd) const;
	bool giver_known(const Reading &rd, const Name &n) const;
	// Through which step node x says the log of this node's stage is put, of what its nodes log alike (LogTo::shared, of
	// the lane's admission; NONE: it says nothing of the lane now, does not answer, or is not on the stage); log_heard:
	// the most the stage's nodes say (NONE: none says, or it is on no shard). What they say now, not the most one ever
	// said: a step no node of the stage holds is not filled, it is made (Lane::fill)
	int32_t log_said(int32_t x, const Reading &rd) const;
	int32_t log_heard(const Reading &rd) const;
	int maker_most(const Reading &rd, const Name &n, int enough = 2) const;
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
	// (turn: which of several alike, the value's turn: place(), and for a log's value its step on from it, Asking::ask)
	int32_t giver(const Want &w, const std::vector<int32_t> &xs, int32_t last, const Reading &rd, int32_t own, uint32_t turn) const;
	int32_t maker_to_ask(const Want &w, const std::vector<int32_t> &xs, int32_t last, const Reading &rd, int32_t own, uint64_t since, uint32_t turn) const;
	bool own_makes_soon(const Want &w, const Asked &a, const Reading &rd) const;
	// asked_serial: counts the changes of what the candidates kept with an owner's asks were made by, of the owner's own
	// and the process's (of no lane: none is kept)
	Whom whom(const Want &w, Asked &a, const Reading &rd, uint32_t turn, uint64_t asked_serial) const;
	Whom whom_anew(const Want &w, Asked &a, const Reading &rd, uint32_t turn) const;	// ... by the evidence as it is, nothing kept
	Whom of_its_pieces(Whom d, const Asked &a) const;
	uint32_t place() const;	// its place among its stage's nodes: whom of several alike it asks
	// a value n came, or was made here: what was made with it and is asked for (in) is late a moment after
	void expect_made_with(Fetch &in, const Name &n) const;
};

}	// namespace protocol
