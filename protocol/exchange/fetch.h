// What an endpoint lacks and asks for, name by name: the names wanted, each at its place in the order they are asked
// for, with the state of its ask (of whom, the window, when), and the pieces of each as they arrive, until a value is
// whole. It knows names and pieces, not why a name is wanted nor of whom it is asked: its owner says both.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <list>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "protocol/transport/datagram.h"
#include "protocol/base/graph.h"
#include "protocol/base/names.h"
#include "protocol/evidence/placement.h"
#include "protocol/serving/needs.h"
#include "protocol/transport/pieces.h"

namespace protocol {

// A name wanted: what a need is asked by
struct Want {
	Name name;
	// wanted to make what another node asked for: that node, which likely holds it (-1: none)
	int32_t hint = -1;
	// A sum this node makes from the parts wanted in its group: while each of those parts is on its way, the sum is
	// asked only of a node that holds it.
	bool lazy = false;
	HoldsUp holds_up = HoldsUp::asked;	// its need's
	// Wanted to fill its stage's log (Need::Of::log): asked only of the nodes of its stage, whose logs hold it as
	// its own will; each step's value of a different one of them in turn.
	bool peer = false;
	Class of = Class::step;	// what it is wanted for: said with the ask
	bool said = false;	// the hint said that it holds it: asked of that one alone, while it answers
	bool operator==(const Want &) const = default;
};

struct Fetch;
// What a node is to a value, when an ask for the value may be left with it (to_make). no: it is not to make it.
// unheard: it stands in for the asker's counterpart, which is gone, and has not answered (Asked::stands_in). later,
// soon: it is to make it later, or soon.
enum class Maker : uint8_t { no, unheard, later, soon };
struct Asked {
	int32_t to = -1;	// the node asked (-1: none)
	uint64_t lacked_since = 0;	// when it began to lack it
	// When it was last looked for by name while its ask was with another node: among its counterpart and its own
	// shard's nodes (shard_looked_at); at the next of its other candidates (next_looked_at).
	uint64_t shard_looked_at = 0, next_looked_at = 0;
	// Its turn through its candidates by name (by_name), a cursor: where it began and how far it came. A node asked
	// by name is not asked by name again until the turn is over, and nothing else is held against it: if it says
	// since that it holds the value, or is to make it, that is acted on at once.
	Placement::Turn named;
	// Its counterpart had said nothing when the ask was left with it, and did not answer it: it is no longer taken
	// to make the value in this turn, until it says it does.
	bool own_silent = false;
	// A node that holds the value by what came from it, whatever its record says: a piece of the value, or its word
	// that it holds it (Answer). The node asked, once it is such a node; else the latest that is (-1: none).
	int32_t from = -1;
	Life from_life;		// the life it was in then: restarted since, it may hold nothing (its storage wiped)
	// What the node it goes on asking (from) last said of the value (of -1: nothing yet); its next word is judged
	// against it (Fetch::answered). at: when, by that node's clock. in, ahead: how many bytes of the class it was
	// asked as were to leave before it. gave: whether a piece of the value came from it since. Cleared when another
	// node is asked.
	struct Word {
		int32_t of = -1;
		Stamp at;
		Class in = Class::step;
		uint32_t ahead = 0;
		bool gave = false;
	} word;
	// between its last two words it neither gave more of the value nor came nearer to giving it: it is passed when
	// the value is next asked for
	bool still = false;
	Maker maker = Maker::no;	// what the node asked is to the value, by its record
	bool on_its_way() const { return to >= 0 && (taken || (left && maker == Maker::soon)); }
	// how it was asked last (Whom): of a node taken to hold it; left with one that is to make it
	bool taken = false, left = false;
	// The nodes this turn is done with, ascending by id: one that said it holds the value and gave nothing of it
	// (still); one taken to hold it that said it does not.
	std::vector<int32_t> passed;
	uint64_t last = 0;	// when a node was last asked for it
	Class of = Class::step;	// the class it was last asked as
	bool no_slot = false;	// it is asked of no one for want of a slot of the link down (Fetch::waits_for_slot)
	// The node asked (to), which is to make the value, keeps the ask: it said so (Answer::kept) in this life of
	// its, having heard this node's stamp `at` (0: it did not say so; or a piece of the value came since, and the
	// ask waits there no more).
	struct Kept {
		Life life;
		uint64_t at = 0;
	} kept;
	// when it is late, waiting on what is to make it: a value made with it came, an answer's time before (0: none did)
	uint64_t late_at = 0;
	// When what is missing of it counts as lost on its way, if it is still missing then (0: nothing says so;
	// Fetch::lost_by). lost_all: all that is missing; else the missing pieces of the run of the parity kept of it.
	uint64_t lost_at = 0;
	bool lost_all = false;
	int32_t lost_of = -1;	// the node it was on its way from
	uint32_t off = 0, len = 0;	// the window asked
	// The node asked may still give of that window: it was asked for it, and has not said since that it neither holds
	// the value nor keeps the ask.
	bool may_give = false;
	// The nodes it went from while each might still give of the window asked of it, ascending by id (Fetch::asks). A
	// piece one of them brings again is a copy that going from it cost (Fetch::Copies).
	std::vector<int32_t> gone_from;
	// ... how many of those times were before any piece of the value came, and the window asked then: what they may
	// cost is counted once the value's size is known.
	uint32_t gone_unsized = 0, gone_len = 0;
	int32_t own = -1;		// its asker's counterpart, as it was asked last
	bool stands_in = false;		// ... which stands in for one that is gone, and has not answered (stands_in)
	uint64_t at() const { return at_; }	// when last asked (0: to be asked now)
	// its ask stands as it was left until then (Fetch::stands; 0: it does not stand)
	uint64_t until() const { return until_; }
	// A place in what is wanted (Fetch::groups): of a group, and in the group
	struct Place {
		uint32_t group = 0, at = 0;
		auto operator<=>(const Place &) const = default;
	};
	const Place &place() const { return places_.front(); }	// where its name is wanted: the first of its places

	bool is_passed(int32_t x) const { return std::binary_search(passed.begin(), passed.end(), x); }

private:
	friend struct Fetch;	// which keeps those asked by when, and each at its name's places
	uint64_t at_ = 0, until_ = 0;
	// while it stands: its places in Fetch::standing and standing_at
	std::multimap<uint64_t, Asked *>::iterator stands_until;
	std::multimap<int32_t, Asked *>::iterator stands_at;
	std::vector<Place> places_;		// where its name is wanted, in their order
	std::list<Asked *>::iterator turn;	// its place in Fetch::by_when
};
// What is wanted, the ask of each name, and the pieces arriving. What is wanted is set place by place, only where it
// changed (want): a change at one place costs the work of that place's names, however many are wanted. A name is
// examined when it is due to be asked: at once, then again some time after it was last asked (due), whether pieces of
// it arrive meanwhile or not; or, when its ask stands where it was left with nothing new to say, only when it is to be
// said again (stands).
struct Fetch {
	std::map<Name, Assembly> coming;	// by name asked: its pieces
	// by name wanted (except one whose value came whole since what is wanted was last set)
	std::map<Name, Asked> asked;
	// What is wanted, in the order it is asked for: group by group, and within a group place by place (nullopt:
	// nothing at that place now). A name wanted at several places is asked for once, as the first of them has it.
	std::vector<std::vector<std::optional<Want>>> groups;
	const Want &want(const Asked &a) const { return *groups[a.place().group][a.place().at]; }
	std::vector<Want> wants() const;	// ... each name once
	bool parts_come(const Asked &sum) const	// each part wanted in the sum's group is on its way
	{
		for (const std::optional<Want> &w : groups[sum.place().group])
			if (w && w->name.kind == Kind::part)
				if (const auto it = asked.find(w->name); it != asked.end() && !it->second.on_its_way())
					return false;
		return true;
	}
	// noted: where each name is appended when its pieces start or stop arriving (nullptr: nowhere)
	explicit Fetch(std::vector<Name> *noted = nullptr) : noted(noted) {}
	Fetch(Fetch &&) = default;	// by_when points into asked: moved, never copied
	Fetch &operator=(Fetch &&) = default;
	std::vector<Name> *noted;
	// Setting what is wanted. groups_are and places_are size it; want(group, at, w) sets one place; want(group, ws)
	// sets a group's places in order, and nothing else there. said() commits once all is set: a name no longer
	// wanted at any place is asked no more, and its pieces are dropped; a name newly wanted is due now, and so is
	// one whose value came whole and is still wanted.
	void groups_are(size_t n);
	void places_are(size_t group, size_t n);
	void want(size_t group, size_t at, const std::optional<Want> &w);
	void want(size_t group, const std::vector<Want> &ws);
	void said();
	void say(const std::vector<Want> &ws)	// all of it, as one group
	{
		groups_are(1);
		want(0, ws);
		said();
	}
	// a was asked at `at` (0: it is due now). `at` must be no earlier than any given before.
	void asked_at(Asked &a, uint64_t at)
	{
		std::list<Asked *> &of = stood(a);
		a.at_ = at;
		by_when.splice(at != 0 ? by_when.end() : by_when.begin(), of, a.turn);
	}
	// What is missing of a counts as lost on its way if it is still missing at `at`. The evidence is what arrived:
	// a parity of its pieces with more than one of them missing (the pieces of that parity's run left before it);
	// or, when the node that makes it keeps its ask, a piece of a value that node made after it (all: the node gave
	// all that was asked of it as it made it, before that later value). A datagram arrives at most a jitter span
	// before one sent ahead of it, so what has not arrived by then will not.
	//
	// a is examined at `at` however its ask stands, and what was lost is asked for as lost (Ask::lost). Once all
	// that is missing is taken as lost, the earliest time stands; else the latest parity's, which is the one kept.
	void lost_by(Asked &a, uint64_t at, bool all, int32_t of)
	{
		if (a.lost_at != 0 && a.lost_all)
			return;
		a.lost_at = at;
		a.lost_all = all;
		a.lost_of = of;
		lost_next = lost_next != 0 ? std::min(lost_next, at) : at;
	}
	// the lost_at of some ask has come: it is to be examined
	bool lost_due(uint64_t now) const { return lost_next != 0 && lost_next <= now; }
	// Node x says, in that life of its and having heard this node's stamp `at`, that it keeps the asks left with it
	// as before (AsBefore): for each ask it had said it keeps, that is its word again.
	void kept_still(int32_t x, const Life &life, uint64_t at)
	{
		for (auto &[n, a] : asked)
			if (a.to == x && a.kept.at != 0 && a.kept.life == life)
				a.kept.at = std::max(a.kept.at, at);
	}
	// If a's lost_at has come: clears it and returns true, with what to ask for as lost (all: all that is missing;
	// else the parity's run) and of which node.
	bool lost_now(Asked &a, uint64_t now, bool &all, int32_t &of)
	{
		if (a.lost_at == 0 || now < a.lost_at)
			return false;
		all = a.lost_all;
		of = a.lost_of;
		a.lost_at = 0;
		a.lost_all = false;
		a.lost_of = -1;
		return true;
	}
	// a's ask stands as it was left until `until` (later than now), whatever time passes meanwhile: the node it is
	// left with keeps it, and there is nothing new to say. It is examined then, or sooner: when it is asked or a
	// piece of it comes (asked_at), when what is wanted of it changes (want), when the node it waits at says
	// otherwise of it (answered), or when what is heard of that node changes (heard). Called again, the earlier
	// time stands.
	void stands(Asked &a, uint64_t until)
	{
		if (a.until_ != 0 && a.until_ <= until)
			return;
		std::list<Asked *> &of = stood(a);
		a.until_ = until;
		a.stands_until = standing.emplace(until, &a);
		a.stands_at = standing_at.emplace(a.to, &a);
		stand.splice(stand.end(), of, a.turn);
	}
	// What is heard of node x changed (what it says of itself or of its lane, whether it answers, its life): the
	// asks that stand at x are due now, to be judged by what it said last.
	void heard(int32_t x)
	{
		for (auto s = standing_at.find(x); s != standing_at.end(); s = standing_at.find(x))
			asked_at(*s->second, 0);
	}
	size_t stand_now() const { return stand.size(); }	// how many asks stand
	// if a's ask stands, it stands no later than `by`
	void looked_by(Asked &a, uint64_t by)
	{
		if (a.until_ > by)
			stands(a, by);
	}
	// Value n arrived, or was made here: whatever was made together with it (Graph::made_together) and is still
	// lacked is late at `late`, an answer's time from now, because its maker had it when n was made. From then on
	// it is asked for each time.
	void made_with(const Graph &graph, const Name &n, uint64_t late)
	{
		for (auto &[m, a] : asked)
			if ((a.late_at == 0 || a.late_at > late) && graph.made_together(n, m)) {
				a.late_at = late;
				looked_by(a, late);
			}
	}
	// Those due now, in the list's order: due at once (those whose ask stood until now among them), or last asked
	// `again` ago or more.
	std::vector<Asked *> due(uint64_t now, uint64_t again);
	// Something is asked for as this class; or is wanted as it and asked of no one only for want of a slot: it
	// presses no less than one that is asked.
	bool asks_as(Class of) const
	{
		return std::any_of(asked.begin(), asked.end(), [&](const auto &kv) { return kv.second.no_slot ? want(kv.second).of == of : kv.second.to >= 0 && kv.second.of == of; });
	}
	// What asking a value of one node after another cost, counted. moved: the times an ask went from a node that might
	// still give of the window asked of it; owed: the pieces of those windows, no more of each than the value has from
	// the window's start on, which may come besides what the next node gives. again: the pieces of a value still asked that had come and came once more from a node gone from so, not the
	// one asked now (no more than `owed`, and what the network brought twice); again_other: ... from any other node but
	// the one asked now (one the value was looked for at by name). A parity counts as neither, nor a piece of a value no
	// longer asked.
	struct Copies {
		uint64_t moved = 0, owed = 0, again = 0, again_other = 0;
		Copies &operator+=(const Copies &o)
		{
			moved += o.moved, owed += o.owed, again += o.again, again_other += o.again_other;
			return *this;
		}
	};
	Copies copies;
	// a is asked of x now, as class `of`
	void asks(Asked &a, int32_t x, Class of)
	{
		counted(a, -1);
		if (x != a.to) {
			if (a.to >= 0 && a.may_give) {
				if (const auto at = std::lower_bound(a.gone_from.begin(), a.gone_from.end(), a.to); at == a.gone_from.end() || *at != a.to)
					a.gone_from.insert(at, a.to);
				copies.moved++;
				if (const auto c = coming.find(want(a).name); c != coming.end() && !c->second.have.empty())
					copies.owed += pieces_of(std::min(a.len, c->second.total - std::min(a.off, c->second.total)));
				else {
					a.gone_unsized++;
					a.gone_len = std::max(a.gone_len, a.len);
				}
			}
			if (const auto at = std::lower_bound(a.gone_from.begin(), a.gone_from.end(), x); at != a.gone_from.end() && *at == x)
				a.gone_from.erase(at);
			a.may_give = false;
		}
		a.to = x;
		a.of = of;
		counted(a, 1);
	}
	// By node: how many names are asked of it as a class no step waits for (only nodes of which any is). That is
	// what the node gives this one behind step values.
	const std::map<int32_t, int> &in_bulk() const { return in_bulk_; }
	// The turn through a's candidates is done with x: it is not asked again until the turn is over. unpass: x gives
	// again, and is passed no more.
	static void pass(Asked &a, int32_t x)
	{
		if (const auto it = std::lower_bound(a.passed.begin(), a.passed.end(), x); it == a.passed.end() || *it != x)
			a.passed.insert(it, x);
	}
	// a is examined, to be asked: it lacks the value from now on if it did not already; the node asked last that
	// gave nothing between two words is passed (Asked::still); and with own_unanswered (its counterpart, which the
	// ask was left with on no word of it, has not answered since), the counterpart is no longer taken to make the
	// value in this turn.
	static void looked_at(Asked &a, uint64_t now, bool own_unanswered)
	{
		if (a.lacked_since == 0)
			a.lacked_since = now;
		if (a.still)
			pass(a, a.word.of);
		if (own_unanswered)
			a.own_silent = true;
		a.still = false;
	}
	// the turn through a's candidates is over: no node is passed, the turn by name begins anew, and its counterpart
	// counts as any other node
	static void turn_over(Asked &a)
	{
		a.passed.clear();
		a.named = {};
		a.own_silent = false;
	}
	// how far a's turn by name came (none: it is over, and begins again)
	static void turn_came(Asked &a, const Placement::Turn &to) { a.named = to; }
	// a will be asked of x now (-1: of no one); with_maker: it is left with a node that is to make it. It no longer
	// waits at the node that kept its ask, unless it is left with that same node; and what another node last said
	// of it says nothing of x.
	static void goes_to(Asked &a, int32_t x, bool with_maker)
	{
		if (!with_maker || x != a.to)
			a.kept = {};
		if (x != a.to)
			a.word = {};
	}
	// a is asked of no one now, or is again: the next node to ask has no slot of the link down, and none is free
	// (ByName::waits)
	static void waits_for_slot(Asked &a, bool waits) { a.no_slot = waits; }
	// how a is asked now: of a node taken to hold it; or left with one that is to make it, which is `maker` to the
	// value
	static void asked_as(Asked &a, bool taken, Maker maker, uint64_t now)
	{
		a.taken = taken;
		a.left = maker != Maker::no;
		a.maker = maker;
		a.last = now;
	}
	// a is looked for by name now, while its ask is with another node: among its counterpart and its own shard's
	// nodes (looked_on_shard); at the next of its other candidates (looked_next).
	static void looked_on_shard(Asked &a, uint64_t now) { a.shard_looked_at = now; }
	static void looked_next(Asked &a, uint64_t now) { a.next_looked_at = now; }
	// the window of a asked now, of the node asked
	static void window_is(Asked &a, uint32_t off, uint32_t len) { a.off = off, a.len = len, a.may_give = true; }
	// The asks x keeps are said again together with a's, and their poll periods begin again with a's own: each of
	// them, except a's and those with pieces arriving, is passed to say(name, ask) and counts as kept by x from
	// now, as far as is known here.
	template <class Say> void said_again_at(const Asked &a, int32_t x, uint64_t now, Say &&say)
	{
		for (auto &[other, o] : asked)
			if (&o != &a && o.to == x && o.kept.at != 0 && !coming.count(other)) {
				say(other, std::as_const(o));
				o.kept.at = now;
			}
	}
	// The first piece of a value arrived from node `from`, asked as class `of`. An ask that node keeps, asked as
	// the same class, for a value the node made before that one (before(name)) was lost on its way if it is still
	// missing at `at` (lost_by).
	template <class Before> void lost_behind(int32_t from, Class of, uint64_t at, Before &&before)
	{
		for (auto &[n, a] : asked)
			if (a.to == from && a.kept.at != 0 && a.of == of && before(n))
				lost_by(a, at, true, from);
	}
	// a's counterpart, as things are now (own_node)
	static void counterpart_is(Asked &a, int32_t own, bool stands_in, bool silent) { a.own = own, a.stands_in = stands_in, a.own_silent = silent; }
	static void unpass(Asked &a, int32_t x)
	{
		if (const auto it = std::lower_bound(a.passed.begin(), a.passed.end(), x); it != a.passed.end() && *it == x)
			a.passed.erase(it);
	}
	// What node `of` says of a value asked of it. at: its stamp; echo: the stamp of this node it had heard; apart,
	// by class: the time within which its uplink has sent something of that class (Timing::sends_one).
	//
	// It does not hold the value: if it was asked as a node taken to hold it, it is passed, and the next is asked
	// at once; if the ask was left with it as the node to make the value, it is as it was, and keeps the ask or not
	// (Asked::kept). (No node is to make what is in a storage.)
	//
	// It holds the value: it is the node that gives the value from now on, if none did. The asker stays with it as
	// long as it gives: between its previous word and this one a piece of the value came from it (even if another
	// node brought that piece first), or fewer bytes of the class are to leave before it. With neither, it is
	// passed when the value is next asked for, unless a piece came from it by then (Asked::still). Whatever keeps
	// it from giving is not judged: the asker compares two words of one node, and no clock. The words compared are
	// so far apart that the node sent something in between, if it sends at all. A word that says it is reading is
	// not compared, and the next word after it counts as the first again: a read ends, and only then does what
	// waits for it leave.
	void answered(const Answer &s, int32_t of, const Stamp &at, uint64_t echo, const std::array<uint64_t, classes> &apart);

private:
	uint64_t lost_next = 0;				// no ask's lost_at is earlier than this (0: none has one)
	// names wanted at some place no more, since what is wanted was last committed (said)
	std::vector<Name> left;
	// names whose value came whole since, and where each was wanted
	std::vector<std::pair<Name, std::vector<Asked::Place>>> came;
	void wanted_at(const Name &n, const Asked::Place &p);
	void wanted_no_more_at(const Name &n, const Asked::Place &p);
	std::map<int32_t, int> in_bulk_;	// counted as one is asked of another, and as it goes
	void counted(const Asked &a, int by)
	{
		if (a.to >= 0 && a.of != Class::step && (in_bulk_[a.to] += by) == 0)
			in_bulk_.erase(a.to);
	}
	void goes(std::map<Name, Asked>::iterator a)	// it is asked for no more
	{
		counted(a->second, -1);
		stood(a->second).erase(a->second.turn);
		asked.erase(a);
	}
	// those asked: first those due now, then by when each was last asked, the earliest first
	std::list<Asked *> by_when;
	// Except those whose asks stand (stands): they are in `stand`, indexed by until when (standing) and by the node
	// each stands at (standing_at); those of one time or one node are in the order they came to stand.
	std::list<Asked *> stand;
	std::multimap<uint64_t, Asked *> standing;
	std::multimap<int32_t, Asked *> standing_at;
	// Returns the list a is in, after ending its standing if it stood.
	std::list<Asked *> &stood(Asked &a)
	{
		if (a.until_ == 0)
			return by_when;
		standing.erase(a.stands_until);
		standing_at.erase(a.stands_at);
		a.until_ = 0;
		return stand;
	}
	// node `of` gives the value: a piece of it came from that node
	static void gives(Asked &a, int32_t of)
	{
		unpass(a, of);
		if (a.word.of == of) {
			a.word.gave = true;
			a.still = false;
		}
	}
	// node `of` holds the value, by what came from it
	static void holds(Asked &a, int32_t of, const Life &life)
	{
		if (of == a.to || a.from != a.to) {
			a.from = of;
			a.from_life = life;
		}
	}

public:
	Assembly &comes(const Name &n)	// the assembly of n's pieces, begun if none came yet
	{
		const auto [it, first] = coming.try_emplace(n);
		if (first && noted)
			noted->push_back(n);
		return it->second;
	}
	// A piece of a value it asked for arrived from node `of`, in that life of its. false: not such a piece, or a
	// duplicate. whole: set to the value once every piece has arrived.
	//
	// A parity (Piece::parity) stands for the one missing piece of its run, as if that piece had arrived; with none
	// missing it is nothing (false), with several missing it is kept (Assembly::parity). When half of the window
	// asked has arrived, more is asked at once: the rest and as much again; but not for a value's last
	// window, which has nothing past it to ask for. span: the jitter span on the way
	// from `of`, after which the pieces a kept parity covers are lost if still missing (lost_by). began: set if
	// this is the first piece of the value to arrive.
	bool take(const Piece &p, int32_t of, const Life &life, uint64_t now, std::optional<std::vector<char>> &whole, uint64_t span, bool &began);
	uint64_t held_bytes() const;
	// one line: what it asks and of whom, and the pieces missing of what is arriving
	std::string waits(uint64_t now) const;
};

}	// namespace protocol
