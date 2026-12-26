// What an endpoint lacks and asks for, name by name, and of that what is coming in pieces: the names wanted, each at its
// place in the order they are asked for, with where its ask stands (of whom, the window, when), and the pieces of each as
// they come, until a value is whole. It knows the names and the pieces, not why a name is wanted nor whom it is asked of:
// who owns one says what it wants, a place at a time as it changes, and of whom each is asked.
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
#include "protocol/transport/pieces.h"

namespace protocol {

// From when a value lacked holds the node up: from when it is asked for; from when its KV cache's computation
// stopped for it (KvCache::stopped_at: the all-reduce its step waits at, what its next step begins with while none
// runs); or not yet, asked ahead of the step that takes it, so that it is on its way when the step comes to it
enum class HoldsUp : uint8_t { asked, stopped, not_yet };
// A name wanted: what a need is asked by
struct Want {
	Name name;
	int32_t hint = -1;	// wanted to make what another asked for: who asked, a node that holds it, likely
	// a sum, which this node makes of the parts wanted in its group: while each of those is on its way it is asked only of a
	// node that holds it, and only once one has held it for a poll period (Asking::ask)
	bool lazy = false;
	HoldsUp holds_up = HoldsUp::asked;	// (its need's)
	// wanted to fill its stage's log (Need::Of::log): asked of the nodes of its stage alone, whose logs hold it as its
	// own is to, and of them each step's of another in turn (Sources::candidates, Asking::ask)
	bool peer = false;
	Class of = Class::step;	// what it is wanted for: said with the ask
	bool said = false;	// the hint said that it holds it: asked of that one alone, while it answers
	bool operator==(const Want &) const = default;
};

struct Fetch;
// What a node is to a value an ask of it may be left with (Sources::to_make): it is not to make it; it stands in for the
// asker's counterpart, which is gone, and has not answered (Asked::stands_in); it is to make it later; soon
enum class Maker : uint8_t { no, unheard, later, soon };
struct Asked {
	int32_t to = -1;	// the node it asks
	uint64_t lacked_since = 0;	// when it began to lack it
	// ... last looked for it by name, asked of another meanwhile (Asking::ask): of its counterpart and its own shard's
	// nodes; of the next of its other candidates
	uint64_t shard_looked_at = 0, next_looked_at = 0;
	// Its turn through its candidates by name (Sources::by_name): where it began and how far it came. One asked by name
	// is asked so no more until the turn is over, and nothing else is held against it: what it says of the value since,
	// that it holds it or is to make it, is gone by at once
	Candidates::Turn named;
	// its counterpart had said nothing as the ask was left with it, and did not answer it: it is taken to make the value
	// no more in this turn, until it says so
	bool own_silent = false;
	// A node that holds the value by what came of it, whatever its record says: a piece of the value, or its word that it
	// holds it (Answer). The node asked, once it is one; else the last that is ...
	int32_t from = -1;
	Life from_life;		// ... in that life: started again since, it may hold nothing (its storage emptied)
	// What the node it goes on asking said last of the value (from; none yet: of -1), by which its next word is judged
	// (Fetch::answered): when, by its own clock; how many bytes of the class it was asked for as were to leave before it;
	// and whether it gave a piece of it since. Another node asked, none is kept
	struct Word {
		int32_t of = -1;
		Stamp at;
		Class in = Class::step;
		uint32_t ahead = 0;
		bool gave = false;
	} word;
	bool still = false;	// from that word to the one before, it neither gave more of the value nor came nearer to it: passed as the value is next to be asked for
	Maker maker = Maker::no;	// ... to make it as its record says
	bool on_its_way() const { return to >= 0 && (taken || (left && maker == Maker::soon)); }
	bool taken = false, left = false;	// how it was asked last (Whom): of a node taken to hold it; left with one that is to make it
	// The nodes this turn through its candidates is through with, in the order of their ids: one that said it holds the
	// value and gave nothing of it (still), one taken to hold it that said it does not
	std::vector<int32_t> passed;
	uint64_t last = 0;	// when a node was last asked for it
	Class of = Class::step;	// what it was asked for as last
	// Its ask is kept by the node asked (to), which is to make the value: that one said so (Answer::kept) in this life of
	// its, having heard this node's stamp `at` (0: it did not; or a piece of the value came since, and it waits no more)
	struct Kept {
		Life life;
		uint64_t at = 0;
	} kept;
	uint64_t late_at = 0;	// when it is late, waiting on what is to make it: a value made with it came, an answer's time before; a node that holds it was first seen, a poll period before (0: neither)
	// When what is missing of it is taken to be lost on its way, if it is missing still (0: nothing says so; Fetch::lost_by):
	// all that is missing (lost_all), or the pieces missing of the run of the parity kept of it
	uint64_t lost_at = 0;
	bool lost_all = false;
	int32_t lost_of = -1;	// ... on its way from this node
	uint32_t off = 0, len = 0;	// the window asked
	int32_t own = -1;		// its asker's counterpart, as it was asked last
	bool stands_in = false;		// ... which stands in for one that is gone, and has not answered (Sources::stands_in)
	uint64_t at() const { return at_; }	// when last asked, or a piece last came (0: to be asked now)
	uint64_t until() const { return until_; }	// its ask stands as it was left until then (Fetch::stands; 0: it does not)
	// A place in what is wanted (Fetch::groups): of a group, and in the group
	struct Place {
		uint32_t group = 0, at = 0;
		auto operator<=>(const Place &) const = default;
	};
	const Place &place() const { return places_.front(); }	// where its name is wanted, the first of the places it is

	bool is_passed(int32_t x) const { return std::binary_search(passed.begin(), passed.end(), x); }

private:
	friend struct Fetch;	// which keeps those asked by when, and each at its name's places
	uint64_t at_ = 0, until_ = 0;
	std::multimap<uint64_t, Asked *>::iterator stands_until;	// while it stands: its places in Fetch::standing and standing_at
	std::multimap<int32_t, Asked *>::iterator stands_at;
	std::vector<Place> places_;		// where its name is wanted, in their order
	std::list<Asked *>::iterator turn;	// its place in Fetch::by_when
};
// What it lacks: what it wants, each name asked for, and of that what is coming in pieces. What is wanted is said place by
// place, as it is other than it was there (want): what changes at one place is the work of that place's names, however
// many are wanted. A name is looked at when it is to be asked: at once, and again a while after it was last asked or a
// piece of it last came (due); or, its ask standing where it was left with nothing new to say, when it is to be said
// again and no sooner (stands)
struct Fetch {
	std::map<Name, Assembly> coming;	// each of a name asked
	std::map<Name, Asked> asked;	// of each name wanted (but one whose value came whole since what is wanted was last said)
	// What is wanted, in the order it is asked for: group by group, in a group place by place (none: nothing there now). A
	// name wanted at several places is asked for once, as the first of them has it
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
	// notes: it says of which names pieces began to come or come no more (noted), to an owner that takes the list
	// each time it settles
	explicit Fetch(bool notes = false) : notes(notes) {}
	Fetch(Fetch &&) = default;	// (by_when points into asked: moved, never copied)
	Fetch &operator=(Fetch &&) = default;
	bool notes;
	std::vector<Name> noted;
	// What is wanted: so many groups, so many places in one; at a place; at a group's places one after another, and
	// nothing else there. Then said, once all of it is: a name wanted at no place any
	// more is asked no more, and its pieces go; one wanted anew is to be asked now, and so is one whose value came whole
	// and that is wanted still
	void groups_are(size_t n);
	void places_are(size_t group, size_t n);
	void want(size_t group, size_t at, const std::optional<Want> &w);
	void want(size_t group, const std::vector<Want> &ws);
	void said();
	void say(const std::vector<Want> &ws)	// ... all of it, of one group
	{
		groups_are(1);
		want(0, ws);
		said();
	}
	// a is asked, or a piece of it came, at `at`, never earlier than any before (0: it is to be asked now)
	void asked_at(Asked &a, uint64_t at)
	{
		std::list<Asked *> &of = stood(a);
		a.at_ = at;
		by_when.splice(at != 0 ? by_when.end() : by_when.begin(), of, a.turn);
	}
	// What is missing of a was lost on its way if it is missing still at `at`, by what came: a parity of its pieces with
	// more than one of them missing (the pieces of that parity's run: they left before it); or, its ask kept by the node
	// that makes it, a piece of a value that node made after it (all: the node gave all that was asked of it as it made
	// it, before that one). A datagram comes a jitter's span before one sent ahead of it at the most, so what has not
	// come by then does not. It is looked at then, however its ask stands, and what was lost asked for as that
	// (Asking::ask; Ask::lost). All that is missing once taken so, the earliest time stands; else the latest parity's,
	// which is the one kept
	void lost_by(Asked &a, uint64_t at, bool all, int32_t of)
	{
		if (a.lost_at != 0 && a.lost_all)
			return;
		a.lost_at = at;
		a.lost_all = all;
		a.lost_of = of;
		lost_next = lost_next != 0 ? std::min(lost_next, at) : at;
	}
	// one's time is come: to be looked at
	bool lost_due(uint64_t now) const { return lost_next != 0 && lost_next <= now; }
	// Node x says, in that life of its and having heard this node's stamp `at`, that it keeps the asks left with it as
	// before (AsBefore): of each it had said it keeps, that is its word again
	void kept_still(int32_t x, const Life &life, uint64_t at)
	{
		for (auto &[n, a] : asked)
			if (a.to == x && a.kept.at != 0 && a.kept.life == life)
				a.kept.at = std::max(a.kept.at, at);
	}
	// ... that time come, it is asked for so now, of that node: true, and which (all: all that is missing; else the
	// run's), and of whom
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
	// a's ask stands as it was left until `until` (after now), whatever time goes by meanwhile: the node it is left with
	// keeps it, and it has nothing new to say. It is looked at then; or sooner, once it is asked or a piece of it comes
	// (asked_at), what is wanted of it is other (want), the node it waits at says otherwise of it (answered), or what is
	// heard of that node is other than it was (heard). Called again, the earlier time stands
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
	// What is heard of node x is other than it was (what it says of itself or of its lane, whether it answers, its
	// life): the asks that stand at it are looked at now, as the latest it said has them
	void heard(int32_t x)
	{
		for (auto s = standing_at.find(x); s != standing_at.end(); s = standing_at.find(x))
			asked_at(*s->second, 0);
	}
	size_t stand_now() const { return stand.size(); }	// how many stand
	// ... no later than `by`, if it stands
	void looked_by(Asked &a, uint64_t by)
	{
		if (a.until_ > by)
			stands(a, by);
	}
	// those to ask now, in the list's order: to be asked now (one whose ask stood until now among them), or last asked
	// so long ago (again)
	std::vector<Asked *> due(uint64_t now, uint64_t again);
	bool asks_as(Class of) const	// something is asked for as of this class
	{
		return std::any_of(asked.begin(), asked.end(), [&](const auto &kv) { return kv.second.to >= 0 && kv.second.of == of; });
	}
	// a is asked of x now, for what it is wanted for (of)
	void asks(Asked &a, int32_t x, Class of)
	{
		counted(a, -1);
		a.to = x;
		a.of = of;
		counted(a, 1);
	}
	// so many are asked of each node as of a class no step waits for (of those of which any is): what it gives this one
	// behind a step's values
	const std::map<int32_t, int> &in_bulk() const { return in_bulk_; }
	// The turn through a's candidates is through with x: it is asked no more until the turn is over (Asking::ask); it
	// gives again: it is not
	static void pass(Asked &a, int32_t x)
	{
		if (const auto it = std::lower_bound(a.passed.begin(), a.passed.end(), x); it == a.passed.end() || *it != x)
			a.passed.insert(it, x);
	}
	static void unpass(Asked &a, int32_t x)
	{
		if (const auto it = std::lower_bound(a.passed.begin(), a.passed.end(), x); it != a.passed.end() && *it == x)
			a.passed.erase(it);
	}
	// What node `of` says of a value asked of it (at: its stamp; echo: this node's it had heard; apart, by class: by then
	// its link up has sent something of the class, Timing::sends_one).
	//
	// It does not hold it: the node asked, taken to hold it, is passed, and the next asked at once; one the ask is left
	// with, which is to make the value, is as it was, and keeps the ask or not (Asked::kept). (What is in a storage no node
	// is to make.) It holds it: it is the one that gives the value from now, if none did. And the asker stays with it as
	// long as it gives: from its word before to this one a piece of the value came of it, though another brought that
	// piece first, or fewer bytes of the class are to leave before it. Neither, it is passed as the value is next to be
	// asked for, if nothing of it came of it by then (`still`): whatever it is that keeps it from giving, and with no
	// judgment of it, for the asker compares two words of one node, and no clock. Compared are words so far apart that the
	// node sent something meanwhile, if it sends. That it reads is no such word, and the next after it is the first again:
	// a read ends, and what waits for it leaves only then
	void answered(const Answer &s, int32_t of, const Stamp &at, uint64_t echo, const std::array<uint64_t, classes> &apart);

private:
	uint64_t lost_next = 0;				// none of those to be looked at as lost (lost_by) is so before this (0: there is none)
	std::vector<Name> left;				// wanted at a place no more, since it was said
	std::vector<std::pair<Name, std::vector<Asked::Place>>> came;	// whose value came whole since, and where it was wanted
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
	std::list<Asked *> by_when;	// those asked: first those to be asked now, then by when each was last asked, the earliest first
	// ... but those whose asks stand (stands), which are in a list of their own: by until when, and by the node each
	// stands at (those of one time or one node in the order they came to stand)
	std::list<Asked *> stand;
	std::multimap<uint64_t, Asked *> standing;
	std::multimap<int32_t, Asked *> standing_at;
	// the list a is in: its ask stands no more, if it did
	std::list<Asked *> &stood(Asked &a)
	{
		if (a.until_ == 0)
			return by_when;
		standing.erase(a.stands_until);
		standing_at.erase(a.stands_at);
		a.until_ = 0;
		return stand;
	}
	// ... and gives it: a piece of the value came of it
	static void gives(Asked &a, int32_t of)
	{
		unpass(a, of);
		if (a.word.of == of) {
			a.word.gave = true;
			a.still = false;
		}
	}
	// node `of` holds the value, by what came of it
	static void holds(Asked &a, int32_t of, const Life &life)
	{
		if (of == a.to || a.from != a.to) {
			a.from = of;
			a.from_life = life;
		}
	}

public:
	Assembly &comes(const Name &n)	// the pieces of n as they come: begun if none came yet
	{
		const auto [it, first] = coming.try_emplace(n);
		if (first && notes)
			noted.push_back(n);
		return it->second;
	}
	// a piece of a value it asked for, come of node `of` in that life of its: false, not one, or it came before; whole: the value, once every piece came.
	// A parity (Piece::parity) is the one piece missing of its run, as if that piece came; with none missing it is
	// nothing (false), with several it is kept (Assembly::parity). A window half come is asked on at once, the rest and
	// as much again; last_once: but not a value's last window, which has nothing past it to ask for
	// (Settings::last_window_once). span: the jitter's span on the way from `of`, after which the pieces a parity kept
	// is of are lost if they are missing still (lost_by). began: set if it is the first piece of the value that came
	bool take(const Piece &p, int32_t of, const Life &life, uint64_t now, std::optional<std::vector<char>> &whole, bool last_once, uint64_t span, bool &began);
	uint64_t held_bytes() const;
	std::string waits(uint64_t now) const;	// what it asks and of whom, and the pieces missing of what comes: on a line
};

}	// namespace protocol
