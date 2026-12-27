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
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "protocol/transport/datagram.h"
#include "protocol/base/graph.h"
#include "protocol/base/names.h"
#include "protocol/evidence/placement.h"
#include "protocol/exchange/slots.h"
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

// What takes a slot of the node's link down (Slots): what comes several at once and no step waits for, a range of
// weights or tables, or a value to fill a log. It is asked of a node that has a slot, or while one is free, and only of
// one that may hold it: its ask is left with none that is to make it. (What a header lacks, a request or a token, is a
// datagram each.)
inline bool takes_slot(const Want &w) { return w.of != Class::step && (w.peer || in_storage(w.name)); }

// What a node is to a value, when an ask for the value may be left with it (to_make). no: it is not to make it.
// unheard: it stands in for the asker's counterpart, which is gone, and has not answered (Counterpart). later, soon: it
// is to make it later, or soon.
enum class Maker : uint8_t { no, unheard, later, soon };

// The asker's counterpart for a value (Holders::counterpart)
struct Counterpart {
	int32_t x = -1;		// (-1: none)
	bool stands_in = false;	// it does not answer, and is the counterpart only because others are taken as gone
};

class Fetch;
// The ask of a name wanted, as it stands.
class Asked {
public:
	int32_t to() const { return to_; }			// the node asked (-1: none)
	uint64_t at() const { return at_; }			// when last asked (0: to be asked now)
	uint64_t last() const { return last_; }			// when a node was last asked for it
	uint64_t until() const { return until_; }		// it stands as it was left until then (Fetch::stands; 0: it does not)
	Class of() const { return of_; }			// the class it was last asked as
	uint32_t off() const { return off_; }			// the window asked
	uint32_t len() const { return len_; }
	uint64_t lacked_since() const { return lacked_since_; }	// when it began to lack it
	// How it was asked last: of a node taken to hold the value; or left with one that is to make it, which is `maker` to
	// the value.
	bool taken() const { return taken_; }
	Maker maker() const { return maker_; }
	bool left() const { return maker_ != Maker::no; }
	bool on_its_way() const { return to_ >= 0 && (taken_ || maker_ == Maker::soon); }

	// ---- of whom it may be asked next
	// The nodes this turn is through with, ascending by id: one that said it holds the value and gave nothing of it
	// (still); one taken to hold it that said it does not.
	const std::vector<int32_t> &passed() const { return passed_; }
	bool is_passed(int32_t x) const { return std::binary_search(passed_.begin(), passed_.end(), x); }
	// How far its turn through its candidates by name came (Holders::next). A node asked by name is not asked by name
	// again until the turn is over, and nothing else is held against it.
	const Placement::Turn &named() const { return named_; }
	// A node that holds the value by what came from it, whatever its record says: a piece of the value, or its word that
	// it holds it. The node asked, once it is such a node; else the latest that is (-1: none). And the life it was in
	// then: started again since, it may hold nothing.
	int32_t from() const { return from_; }
	const Life &from_life() const { return from_life_; }
	// Between its last two words that node neither gave more of the value nor came nearer to giving it: it is passed when
	// the value is next asked for.
	bool still() const { return still_; }
	// Its counterpart, as it was asked last. own_silent: it had said nothing when the ask was left with it, and did not
	// answer it; it is no longer taken to make the value in this turn, until it says it does.
	int32_t own() const { return own_; }
	bool stands_in() const { return stands_in_; }
	bool own_silent() const { return own_silent_; }

	// ---- what going from one node to another may cost (Fetch::Copies)
	// The node asked may still give of the window: it was asked for it, and has not said since that it neither holds the
	// value nor keeps the ask.
	bool may_give() const { return may_give_; }
	// The nodes it went from while each might still give of the window asked of it, ascending by id.
	const std::vector<int32_t> &gone_from() const { return gone_from_; }

	// ---- asks kept
	// The node asked, which is to make the value, keeps the ask: it said so (Answer::kept) in this life of its, having
	// heard this node's stamp `at` (0: it did not say so; or a piece of the value came since).
	struct Kept {
		Life life;
		uint64_t at = 0;
	};
	const Kept &kept() const { return kept_; }
	// when it is late, waiting on what is to make it: a value made with it came, an answer's time before (0: none did)
	uint64_t late_at() const { return late_at_; }
	// When it was last looked for by name while its ask was with another node: among its counterpart and its own shard's
	// nodes; at the next of its other candidates.
	uint64_t shard_looked_at() const { return shard_looked_at_; }
	uint64_t next_looked_at() const { return next_looked_at_; }

	// ---- as it is gone about, to be asked (Asker::ask_one)
	// It is examined. It lacks the value from now on if it did not already; the node that stood still is passed; own is
	// its counterpart now. unanswered: the ask was left with its counterpart on no word of it, and it has not answered
	// since. Returns what is to be asked for as lost on its way, if its time has come.
	struct Lost {
		int32_t of = -1;	// the node it was on its way from (-1: nothing was lost)
		bool all = false;	// all that is missing; else what is missing of the run of the parity kept
	};
	Lost looked_at(const Counterpart &own, bool unanswered, uint64_t now);
	// Its turn through its candidates: it is over, and no node is passed, the turn by name begins anew, and its
	// counterpart counts as any other node; it came so far by name; it waits there for a slot of the link down (the next
	// node to ask has none, and none is free), or does not.
	void turn_over();
	void turn_came(const Placement::Turn &to) { named_ = to; }
	void waits_for_slot(bool waits) { no_slot_ = waits; }
	// it is looked for by name now, while its ask is with another node (shard_looked_at, next_looked_at)
	void looked_on_shard(uint64_t now) { shard_looked_at_ = now; }
	void looked_next(uint64_t now) { next_looked_at_ = now; }

private:
	friend class Fetch;
	int32_t to_ = -1;
	uint64_t at_ = 0, last_ = 0, until_ = 0, lacked_since_ = 0;
	Class of_ = Class::step;
	uint32_t off_ = 0, len_ = 0;
	bool taken_ = false;
	Maker maker_ = Maker::no;

	std::vector<int32_t> passed_;
	Placement::Turn named_;
	int32_t from_ = -1;
	Life from_life_;
	// What the node that gives it (from_) last said of the value; its next word is judged against it (Fetch::answered).
	// Cleared when another node is asked.
	struct Word {
		int32_t of = -1;		// whose (-1: nothing yet)
		Stamp at;			// when, by that node's clock
		Class in = Class::step;		// the class it was asked as
		uint32_t ahead = 0;		// how many bytes of that class were to leave before it
		bool gave = false;		// a piece of the value came from it since
	} word_;
	bool still_ = false;
	bool no_slot_ = false;	// it is asked of no one for want of a slot of the link down
	int32_t own_ = -1;
	bool stands_in_ = false, own_silent_ = false;

	bool may_give_ = false;
	std::vector<int32_t> gone_from_;
	// How many of those times were before any piece of the value came, and the longest window asked then: what they may
	// cost is counted once the value's size is known.
	uint32_t gone_unsized_ = 0, gone_len_ = 0;

	Kept kept_;
	uint64_t late_at_ = 0;
	uint64_t shard_looked_at_ = 0, next_looked_at_ = 0;

	// When what is missing of it counts as lost on its way, if it is still missing then (0: nothing says so;
	// Fetch::lost_by). lost_all: all that is missing; else the missing pieces of the run of the parity kept of it.
	uint64_t lost_at_ = 0;
	bool lost_all_ = false;
	int32_t lost_of_ = -1;	// the node it was on its way from

	// A place in what is wanted: of a group, and in the group
	struct Place {
		uint32_t group = 0, at = 0;
		auto operator<=>(const Place &) const = default;
	};
	std::vector<Place> places_;		// where its name is wanted, in their order
	const Place &place() const { return places_.front(); }

	// The turn is through with x: it is not asked again until the turn is over. unpass: x gives again, and is passed no
	// more.
	void pass(int32_t x);
	void unpass(int32_t x);
	void gives(int32_t of);				// node `of` gives the value: a piece of it came from that node
	void holds(int32_t of, const Life &life);	// node `of` holds the value, by what came from it

	std::list<Asked *>::iterator turn_;	// its place in Fetch::by_when_, or in stand_
	// while it stands: its places in Fetch::standing_ and standing_at_
	std::multimap<uint64_t, Asked *>::iterator stands_until_;
	std::multimap<int32_t, Asked *>::iterator stands_at_;
};

// What is wanted, the ask of each name, and the pieces arriving. What is wanted is set place by place, only where it
// changed (want): a change at one place costs the work of that place's names, however many are wanted. A name is
// examined when it is due to be asked: at once, then again some time after it was last asked (due), whether pieces of
// it arrive meanwhile or not; or, when its ask stands where it was left with nothing new to say, only when it is to be
// said again (stands).
class Fetch {
public:
	// slots: where what is asked of each node as a class no step waits for is counted. noted: where each name is
	// appended when its pieces start or stop arriving. (nullptr: nowhere)
	explicit Fetch(Slots *slots = nullptr, std::vector<Name> *noted = nullptr) : slots_(slots), noted_(noted) {}
	~Fetch();	// it asks for nothing any more
	Fetch(const Fetch &) = delete;	// by_when_ points into asked_
	Fetch &operator=(const Fetch &) = delete;

	// ---- what is wanted, in the order it is asked for: group by group, and within a group place by place
	// Setting it. groups_are and places_are size it; want(group, at, w) sets one place (nullopt: nothing at that place);
	// want(group, ws) sets a group's places in order, and nothing else there. said() commits once all is set: a name no
	// longer wanted at any place is asked no more, and its pieces are dropped; a name newly wanted is due now, and so is
	// one whose value came whole and is still wanted. say(ws): all of it, as one group.
	void groups_are(size_t n);
	void places_are(size_t group, size_t n);
	void want(size_t group, size_t at, const std::optional<Want> &w);
	void want(size_t group, const std::vector<Want> &ws);
	void said();
	void say(const std::vector<Want> &ws);
	std::vector<Want> wants() const;	// each name once: a name wanted at several places as the first of them has it
	const Want &want(const Asked &a) const { return *groups_[a.place().group][a.place().at]; }
	// The ask of a name wanted (nullptr: it is not wanted, or its value came whole since that was last set).
	Asked *find(const Name &n);
	const Asked *find(const Name &n) const { return const_cast<Fetch *>(this)->find(n); }
	size_t size() const { return asked_.size(); }
	const Assembly *coming(const Name &n) const;	// its pieces (nullptr: none came)
	bool parts_come(const Asked &sum) const;	// each part wanted in the sum's group is on its way
	// Something is asked for as this class; or is wanted as it and asked of no one only for want of a slot: it presses
	// no less than one that is asked.
	bool asks_as(Class of) const;

	// ---- asking: each that is due is looked at, then the node to ask is found by what its ask says then, then it goes
	// to that node, and is asked of it (Asker::ask_one)
	// Those due now, in the list's order: due at once (those whose ask stood until now among them), or last asked `again`
	// ago or more. heard: the nodes of which what is heard changed (what one says of itself or of its lane, whether it
	// answers, its life): the asks that stand at one are due now, to be judged by what it said last.
	std::vector<Asked *> due(const std::vector<int32_t> &heard, uint64_t now, uint64_t again);
	// To verify: `as` are those due, and those that stand are as many as it has, by looking at every name wanted.
	bool is_due(const std::vector<Asked *> &as, uint64_t now, uint64_t again) const;
	// a was asked, or left as it is, at `at` (0: it is due now). `at` must be no earlier than any given before.
	void asked_at(Asked &a, uint64_t at);
	// a is asked of x now (-1: of no one, and it is looked at again an ask's time after): a node taken to hold the value;
	// or its ask is left with one that is `maker` to it. It no longer waits at the node that kept its ask, unless it is
	// left with that same node; and what another node last said of it says nothing of x.
	void goes_to(Asked &a, int32_t x, bool taken, Maker maker, uint64_t now);
	// ... and is said to it: returns the pieces to ask for. Those missing in the window from the first one missing on (those
	// that came after a lost one stay). lost: what Asked::looked_at said; what was on its way from x is asked for as lost, of a
	// parity's run alone if the parity is kept still (the rest may be on its way). What takes a slot is asked of a node
	// only for what it holds (Ask::ready): one that kept the ask would give it once it has it, its slot long free.
	std::vector<Ask> asks(Asked &a, int32_t x, uint32_t window, const Asked::Lost &lost);
	// a's ask stands as it was left until `until` (later than now), whatever time passes meanwhile: the node it is
	// left with keeps it, and there is nothing new to say. It is examined then, or sooner: when it is asked or a
	// piece of it comes, when what is wanted of it changes, when the node it waits at says otherwise of it, or when what
	// is heard of that node changes. Called again, the earlier time stands.
	void stands(Asked &a, uint64_t until);
	size_t stand_now() const { return stand_.size(); }	// how many asks stand
	void looked_by(Asked &a, uint64_t by);			// if a's ask stands, it stands no later than `by`

	// ---- what comes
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
	// A piece of a value it asked for arrived from node `of`, in that life of its.
	//
	// A parity (Piece::parity) stands for the one missing piece of its run, as if that piece had arrived; with none
	// missing it is nothing, with several missing it is kept (Assembly::parity). When half of the window asked has
	// arrived, more is asked at once: the rest and as much again; but not for a value's last window, which has nothing
	// past it to ask for. span: the jitter span on the way from `of`, after which the pieces a kept parity covers are
	// lost if still missing (lost_by).
	struct Took {
		bool taken = false;	// it is a piece asked for, and no duplicate
		bool began = false;	// ... the first of its value to arrive
		Class of = Class::step;	// the class the value was asked as
		std::optional<std::vector<char>> whole;	// the value, once every piece has arrived
	};
	Took take(const Piece &p, int32_t of, const Life &life, uint64_t now, uint64_t span);
	// the time by which some ask's missing pieces count as lost has come: it is to be examined
	bool lost_due(uint64_t now) const { return lost_next_ != 0 && lost_next_ <= now; }

	// ---- asks kept
	// Value n arrived, or was made here: whatever was made together with it (Graph::made_together) and is still
	// lacked is late at `late`, an answer's time from now, because its maker had it when n was made. From then on
	// it is asked for each time.
	void made_with(const Graph &graph, const Name &n, uint64_t late);
	// The first piece of a value arrived from node `from`, asked as class `of`. An ask that node keeps, asked as
	// the same class, for a value the node made before that one (before(name)) was lost on its way if it is still
	// missing at `at` (lost_by).
	template <class Before> void lost_behind(int32_t from, Class of, uint64_t at, Before &&before)
	{
		for (auto &[n, a] : asked_)
			if (a.to_ == from && a.kept_.at != 0 && a.of_ == of && before(n))
				lost_by(a, at, true, from);
	}
	// Node x says, in that life of its and having heard this node's stamp `at`, that it keeps the asks left with it
	// as before (AsBefore): for each ask it had said it keeps, that is its word again.
	void kept_still(int32_t x, const Life &life, uint64_t at);
	// The names whose asks x said it keeps (nullopt: not each of them in this life of its, or pieces of one arrive).
	std::optional<std::vector<Name>> kept_at(int32_t x, const Life &life) const;
	// The asks the node a is asked of keeps are said again together with a's, and their poll periods begin again with
	// a's own: each of them, except a's and those with pieces arriving, counts as kept there from now, as far as is known
	// here. Returns them, as they were said last.
	std::vector<Ask> said_again(const Asked &a, uint64_t now);

	// ----
	// What asking a value of one node after another cost, counted. moved: the times an ask went from a node that might
	// still give of the window asked of it; owed: the pieces of those windows, no more of each than the value has from
	// the window's start on, which may come besides what the next node gives. again: the pieces of a value still asked
	// that had come and came once more from a node gone from so, not the one asked now (no more than `owed`, and what
	// the network brought twice); again_other: ... from any other node but the one asked now (one the value was looked
	// for at by name). A parity counts as neither, nor a piece of a value no longer asked.
	struct Copies {
		uint64_t moved = 0, owed = 0, again = 0, again_other = 0;
		Copies &operator+=(const Copies &o)
		{
			moved += o.moved, owed += o.owed, again += o.again, again_other += o.again_other;
			return *this;
		}
	};
	const Copies &copies() const { return copies_; }
	uint64_t held_bytes() const;
	// one line: what it asks and of whom, and the pieces missing of what is arriving
	std::string waits(uint64_t now) const;

private:
	Slots *const slots_;
	std::vector<Name> *const noted_;
	std::map<Name, Assembly> coming_;	// by name asked: its pieces
	std::map<Name, Asked> asked_;		// by name wanted (except one whose value came whole since that was last set)
	std::vector<std::vector<std::optional<Want>>> groups_;	// what is wanted, by place
	// names wanted at some place no more, since what is wanted was last committed (said)
	std::vector<Name> left_;
	// names whose value came whole since, and where each was wanted
	std::vector<std::pair<Name, std::vector<Asked::Place>>> came_;
	// those asked: first those due now, then by when each was last asked, the earliest first
	std::list<Asked *> by_when_;
	// Except those whose asks stand (stands): they are in `stand_`, indexed by until when (standing_) and by the node
	// each stands at (standing_at_); those of one time or one node are in the order they came to stand.
	std::list<Asked *> stand_;
	std::multimap<uint64_t, Asked *> standing_;
	std::multimap<int32_t, Asked *> standing_at_;
	uint64_t lost_next_ = 0;	// no ask's lost_at_ is earlier than this (0: none has one)
	Copies copies_;

	void wanted_at(const Name &n, const Asked::Place &p);
	void wanted_no_more_at(const Name &n, const Asked::Place &p);
	void goes(std::map<Name, Asked>::iterator a);	// it is asked for no more
	void counted(const Asked &a, int by);		// as one is asked of another, and as it goes
	std::list<Asked *> &stood(Asked &a);		// the list a is in, after ending its standing if it stood
	Assembly &comes(const Name &n);			// the assembly of n's pieces, begun if none came yet
	void moves(Asked &a, int32_t x);		// it goes from the node asked to another: what that may cost is counted
	// What is missing of a counts as lost on its way if it is still missing at `at`. The evidence is what arrived:
	// a parity of its pieces with more than one of them missing (the pieces of that parity's run left before it);
	// or, when the node that makes it keeps its ask, a piece of a value that node made after it (all: the node gave
	// all that was asked of it as it made it, before that later value). A datagram arrives at most a jitter span
	// before one sent ahead of it, so what has not arrived by then will not.
	//
	// a is examined at `at` however its ask stands, and what was lost is asked for as lost (Ask::lost). Once all
	// that is missing is taken as lost, the earliest time stands; else the latest parity's, which is the one kept.
	void lost_by(Asked &a, uint64_t at, bool all, int32_t of);
};

}	// namespace protocol
