// What a request lacks at this node, and how it is getting it (docs/protocol.md, "Pulling a missing value"): the wait for
// what its next step needs (ValueWait), the nodes it asked (AskedPeers), and what comes to it in pieces, pulled or
// pushed: values, checkpoints, whole states (IncomingValues). They hold the evidence and what follows from it alone; the
// rule that pulls (pulling.cpp) reads them and asks.
// A request's things, as all of them are (node_request.h): each reads only what its methods are given, and sends, logs and
// counts nothing.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "protocol/layout.h"
#include "protocol/link.h"
#include "protocol/node/directory.h"
#include "protocol/node/node_clock.h"
#include "protocol/node/value_roles.h"
#include "protocol/pieces.h"
#include "protocol/relay.h"
#include "protocol/settings.h"

struct ProtocolTest;

namespace protocol {

// The values coming in pieces (IncomingValues): each an IncomingValue (pieces.h), the values it takes and the
// checkpoints and whole states it is given, from the first piece until it is whole or no longer taken. What came is the
// evidence that a piece is lost (IncomingValue::passed, lost; with what came after it from its senders:
// Pulling::sender_passed) and that a node has the value (its pieces came from it: IncomingValue::from); a checkpoint's
// or a whole state's pieces are asked a window at a time (IncomingValue::BulkPull; BulkPulling::ask_pieces).
class IncomingValues {
public:
	// what came of value n in pieces (nullptr: none)
	const IncomingValue *of(const ValueName &n) const
	{
		auto it = coming.find(n);
		return it != coming.end() ? &it->second : nullptr;
	}
	bool has(const ValueName &n) const { return coming.count(n) > 0; }
	bool empty() const { return coming.empty(); }
	const std::map<ValueName, IncomingValue> &all() const { return coming; }

	// A piece of value n, or of a checkpoint or a whole state, came (m.h.part != 0), from from.src: put together with
	// those that came. A checkpoint's or a state's pieces are of one node's copy: of another's they are not taken; the
	// first is its giver's burst, the rest asked the way it came. Its first piece said until when the rest would have
	// left its sender (on its way: until). Whole: m holds the whole value, and what came of it goes.
	struct PieceCame {
		enum Outcome {
			OTHER_COPY,	// a checkpoint's or a state's piece of another node's copy: not taken
			WRONG,		// a piece that does not fit (IncomingValue::WRONG)
			AGAIN,		// one it had
			NEW,		// one it lacked
			WHOLE,		// its last missing one: m is the whole value
		} outcome;
		bool newly_lost = false;	// of a value (AGAIN, NEW): pieces it now knows lost, or its parity came with
						// pieces lost (they waited for it): pulled at once
		uint64_t trip = 0;		// of a checkpoint or a state (NEW): the trip it times (IncomingValue::came)
	};
	PieceCame piece(const ValueName &n, Msg &m, const ReturnPath &from, uint64_t now, const Link &link);
	// what came of n goes
	void drop(const ValueName &n) { coming.erase(n); }
	// its giver said the pieces of n asked wait on its link up until t (of n coming from src)
	void giver_told(const ValueName &n, int src, uint64_t t);
	// up to k pieces of checkpoint or state n to ask now (IncomingValue::ask)
	PullItem ask(const ValueName &n, int k, uint64_t now, int &lost) { return coming.at(n).ask(n, k, now, lost); }
	// nothing came of n for a while: every piece asked and not come is lost (IncomingValue::all_lost)
	void all_lost(const ValueName &n) { coming.at(n).all_lost(); }

	// What goes, as what it is of goes. Of values: those of the state's steps up to done (a checkpoint stays: of no
	// step of the node's)
	void trim(int32_t done, const ValueRoles &r);
	// the request is over: every value coming goes (the checkpoints go by themselves: Node::drop_checkpoints)
	void drop_values();
	// the head's input of the steps up to top, the last stage's (it has the token)
	void trim_heads(int32_t top, const ValueRoles &r);
	// the checkpoints of the steps the request no longer keeps
	void drop_checkpoints(const CheckpointsKept &kept);
	// a sum came: the partial sum p it stands for
	void stood_for(const ValueName &p) { coming.erase(p); }
	// all-reduce `allreduce` of step `step` has its sum: its partial sums and sums coming
	void allreduce_done(int32_t step, uint32_t allreduce);

private:
	std::map<ValueName, IncomingValue> coming;
};

// The nodes the wait has asked (AskedPeers): by node, how its answers to this node's pulls go, when one is waited for
// and how long the last took. What is asked of whom is the wait's (ValueWait, below); when to ask a node again is read
// here (ask_due).
class AskedPeers {
public:
	// a node asked (pull) in this wait: when its last answer came (0: none to this wait's questions yet), how many
	// questions in a row it has not answered, and whether it was asked before what the wait is for came to be known
	// made (asked again once it has answered)
	struct Peer {
		uint64_t answered = 0;
		int unanswered = 0;
		bool again = false;
	};

	// x was pulled from, by name or by piece, and has not answered yet
	bool pulled(int x) const { return pulled_at.count(x) > 0; }
	bool none_pulled() const { return pulled_at.empty(); }
	// how many of the wait's questions in a row x has not answered
	int unanswered(int x) const
	{
		auto a = asked.find(x);
		return a != asked.end() ? a->second.unanswered : 0;
	}
	// how long x's last answer to a pull from this node took (0: none came yet)
	uint64_t answer_time(int x) const
	{
		auto it = answered_in.find(x);
		return it != answered_in.end() ? it->second : 0;
	}
	// Node x was pulled from and its answer has not come in the time it takes: quiet_ms and as long as its last answer
	// took, twice that for each pull in a row it did not answer (it may be gone, or not know the request), a poll
	// period at most
	bool overdue(int x, const NodeClock &clock, const Settings &set) const;
	// Node x is silent: two of its answers in a row are missing (asked again and that answer overdue too, or asked once
	// more since without one). One answer missing is as likely a datagram lost as a node gone or cut off; two in a row, a
	// node that does not answer. Not only while the last is overdue: a node is asked again as soon as it is (ask_due), and
	// the nodes asked first would be silent together only when their answers fell due in one tick
	bool silent(int x, const NodeClock &clock, const Settings &set) const
	{
		const int k = unanswered(x);
		return k >= 2 || (k == 1 && overdue(x, clock, set));
	}
	// Node x is asked now, by its answers: one never asked in this wait, at once; one asked, once its answer is
	// overdue; one that answered, at once if it was asked before what is waited for came to be known made, else a poll
	// period after it (a maker on its way tells when it has made the value: promise)
	bool ask_due(int x, const NodeClock &clock, const Settings &set) const;

	// x is asked about what the wait is for (WANT_ASK, WANT_SAY) now: one more unanswered if it was waited for
	void asked_now(int x, uint64_t now);
	// x is pulled from by piece now
	void pulled_now(int x, uint64_t now) { pulled_at[x] = now; }
	// x answered a pull (REC_NO), now
	void answered(int x, uint64_t now);
	// what x was asked for came from it, now: its answer, if it was pulled from (as long as it took)
	void answered_by_value(int x, uint64_t now);
	// everything the wait is for came to be known made: each node asked is asked again once it has answered
	void all_known_made()
	{
		for (auto &[x, a] : asked)
			a.again = true;
	}
	// what the wait is for changed: the nodes asked are as not asked; how long each took to answer stays (a node
	// pulled from is waited for that long more)
	void wait_changed()
	{
		asked.clear();
		pulled_at.clear();
	}

private:
	friend struct ::ProtocolTest;
	std::map<int, Peer> asked;
	std::map<int, uint64_t> pulled_at;	// by node: when this node last pulled from it, not answered yet
	std::map<int, uint64_t> answered_in;	// by node: how long its last answer to a pull took (a record, or the
						// first piece of a value pulled from it), kept from one wait to the next
};

enum PullReply : uint8_t {	// of a node that did not give a value pulled from it, as it says itself
	NOT_YET = 1,		// it can still make it, or was never to make it
	PASSED,			// it makes such values and its state is beyond that value (usable or not): not kept, and
				// not made again in this attempt
	NO_HOPE,		// it makes such values and has no usable state, not beyond that value
	HAS,			// it has it (NAME_HAVE): its pieces are pulled from one node that has it
	COMING,			// ... and it is on its way from it (NAME_COMING)
};

// Where a value waited for, or coming in pieces, is in its pulling, by what this node knows of it (Pulling::stage_of).
// The two rounds take theirs: Pulling::ask asks about ASK and ROUND, Pulling::pull_pieces pulls the pieces of PIECES
// and ROUND.
//   WAY     a node said it is on its way here, until when (MissingValue::coming_until): waited for
//   PUSH    nothing of it came, no node said it has it, nothing shows it lost, and it is neither known made nor
//           waited for its time (ValueWait::wait_of): its push waited for
//   ASK     as PUSH, but known made or waited for: asked about
//   PIECES  pieces of it came (as pulled: ValueWait::pulled_as), or a node said it has it, or what came after it from
//           the nodes that send it shows it lost (Pulling::sender_passed): what is missing pulled from one node (a
//           checkpoint's or a whole state's at this node's pace: BulkPulling::tick)
//   ROUND   as PIECES, pulled by piece from every node that can have it with none of it coming (PiecePull::round), no
//           node saying it has it, and known made or waited for: asked about too, as of everyone; the answers show
//           whether it is at a dead end
enum class PullStage : uint8_t { WAY, PUSH, ASK, PIECES, ROUND };

// a value waited for, by the answers to this node's pulls in this wait: one at least came
struct MissingValue {
	std::map<int, PullReply> answers;	// who answered without it, and how
	// the nodes that said straight (not passed on by another node) that they have it and that none of it is on its
	// way from them (HAS): what they pushed of it to this node came before their answer, or is lost
	// (Pulling::sender_passed)
	std::set<int> said_has;
	uint64_t coming_until = 0;	// said to be on its way from a node (COMING): until when, by that node's link up, and
					// quiet_ms (0: none said)
	// a node said it has it
	bool one_has() const
	{
		return std::any_of(answers.begin(), answers.end(), [](const auto &a) { return a.second == HAS; });
	}
};

// a value whose pieces are pulled: from one node at a time (the first of NodeFacts::ask_order), the node, when, the
// pieces missing then, whether it was pulled from that node once more (nothing of it had come), and the nodes pulled
// from before that gave none
struct PiecePull {
	int node = -1;
	uint64_t t = 0;
	int missing = 0;
	bool again = false;
	bool round = false;	// pulled by piece from every node that can have it, none of it coming since: asked about as
				// a value of which nothing came (Pulling::ask), its dead end judged alike
	std::set<int> tried;
};

// The wait (ValueWait): what the request waits for (of its next step, or the checkpoint it would take instead:
// Node::wanted), since when, and what it has learned of it pulling: the answers by value (MissingValue), the pieces of
// each pulled from one node at a time (PiecePull), whether everyone who can have it was asked, a dead end. What it
// learned goes when what it waits for changes, but for when each kind of value last came (kept quiet_ms) and the pulls
// of what still comes in pieces; how the nodes asked answer is AskedPeers'.
class ValueWait {
public:
	// the values it waits for (none: it waits for nothing)
	const std::vector<ValueName> &values() const { return block; }
	bool waits_for(const ValueName &n) const { return std::find(block.begin(), block.end(), n) != block.end(); }
	uint64_t began() const { return t_block; }
	// asked about since all of it was known to be made (Pulling::all_made)
	bool asked_made() const { return asked_made_; }
	// a node that makes a value it waits for said it will not: everyone who can have it is pulled from (since when: 0,
	// none asked yet)
	bool wide() const { return wide_; }
	uint64_t wide_since() const { return t_wide; }
	// a value it waits for is at a dead end
	bool stuck() const { return stuck_; }
	// when its state last became one that cannot go on (0: never); only the simulation's judge reads it
	uint64_t unusable_since() const { return t_unusable; }

	// the answers about value n (nullptr: none came)
	const MissingValue *missing(const ValueName &n) const
	{
		auto it = missing_.find(n);
		return it != missing_.end() ? &it->second : nullptr;
	}
	// how node x answered about value n (0: it did not)
	PullReply reply(const ValueName &n, int x) const;
	// a node said it has value n
	bool one_has(const ValueName &n) const
	{
		const MissingValue *m = missing(n);
		return m && m->one_has();
	}
	// node x said straight it has value n, none of it on its way from it
	bool said_has(const ValueName &n, int x) const
	{
		const MissingValue *m = missing(n);
		return m && m->said_has.count(x);
	}
	// a node said value n is on its way here, and its time has not passed
	bool said_coming(const ValueName &n, const NodeClock &clock) const
	{
		const MissingValue *m = missing(n);
		return m && m->coming_until && !clock.reached(m->coming_until);
	}
	// the pull of the pieces of value t (as pulled: pulled_as; nullptr: none)
	const PiecePull *piece_pull(const ValueName &t) const
	{
		auto it = pulls.find(t);
		return it != pulls.end() ? &it->second : nullptr;
	}
	// everyone who can have what it waits for has been asked, and has had the time to answer (`wait`): since it was
	// asked of everyone, and since the answers last changed (a node not heard for a while, as after a cut, counts as
	// gone until it answers: the first answers back must not end the wait for it)
	bool answers_settled(const NodeClock &clock, uint64_t wait) const
	{
		return t_wide && clock.reached(std::max(t_wide, t_no) + wait);
	}
	// Value n is at a dead end: every node that can have it and can be pulled from has answered, none with the value,
	// and one at least of those that make it is beyond it. Then nobody has it, and its shard's front is past it: nobody
	// makes it again in this attempt (a node of the shard behind the front takes the front's whole state). Only a value that can be (ValueRoles::may_dead_end). there: the nodes
	// that can have it (Pulling::targets) that are there
	bool dead_end(const ValueName &n, const std::vector<int> &there, const Directory &directory, const ValueRoles &r) const;
	// Get: the checkpoint n pulled is at a dead end: every holder that is there (there) has said it has not (one that
	// has it and sends it later says it is on its way: not a "no"; one whose pieces of it are here is not asked
	// whether it has it)
	bool checkpoint_dead_end(const ValueName &n, const std::vector<int> &there, const IncomingValues &incoming) const;
	// How long a value of which nothing came is waited for before it is asked about, unless known to be made: a
	// partial sum, Settings::quiet_ms (the stage's nodes come to an all-reduce at about the same time); a
	// stage's input, a token, a checkpoint, Settings::ask_after_ms (the stage before computes a whole step meanwhile)
	static uint64_t wait_of(const ValueName &n, const Settings &set)
	{
		return ms_ns(ValueRoles::of_allreduce(n) ? set.quiet_ms : set.ask_after_ms);
	}
	// Something of a value waited for, or of the all-reduce one is of, came within quiet_ms: what is behind it on
	// the link down may be the value of which nothing came yet
	bool still_coming(const NodeClock &clock, const ValueRoles &r, const Settings &set) const;
	// what is pulled for value n waited for: a partial sum whose all-reduce's sum is coming in pieces, the sum (a slice
	// of one, that slice of the sum), which stands for it, until the sum has been pulled by piece from every node that
	// can have it, none of it coming (PiecePull::round); then the partial sum itself. A node of the shard that makes a
	// slice of the sum, given part of it by another node of its shard that is then gone, so makes it of its own
	// inputs: waiting for the slice, it would wait for what it makes, and its "not yet" would hold the stage.
	ValueName pulled_as(const ValueName &n, const IncomingValues &incoming, const ValueRoles &r, const Layout &lay) const;
	// a value of group grp (ValueRoles::group) coming from node x answers this node's ask: x was asked for it (WANT_ASK)
	// or pulled its pieces
	bool answers_ask(const ValueName &grp, int x, const ValueRoles &r) const;
	// Value grp (an all-reduce's partial sums: their ValueRoles::group) was asked for from a node (WANT_ASK) that has
	// not answered and is not overdue, and that answered the question before (one that missed it is no evidence of an
	// answer coming): what it gives is waited for
	bool asked_for(const ValueName &grp, const AskedPeers &asked, const NodeClock &clock, const Settings &set) const;

	// It waits for w now, looked at whenever that may have changed: true when that is not what it waited for, the wait
	// begun anew (AskedPeers::wait_changed goes with it). A state that cannot go on still cannot while what it waits for
	// of its step is the same: only the checkpoint it would take instead changed (Get)
	bool wait_for(std::vector<ValueName> w, uint64_t now, const Settings &set, const IncomingValues &incoming);
	// it waits for nothing: the step it waited in is done, or its state goes or is replaced (AskedPeers::wait_changed
	// goes with it)
	void wait_ends(uint64_t now, const Settings &set, const IncomingValues &incoming);
	// a value of group grp (ValueRoles::group), or a piece of it, came now
	void came(const ValueName &grp, uint64_t now) { last_in[grp] = now; }
	// it is asked about once all of it is known to be made
	void asked_as_made() { asked_made_ = true; }
	// of the nodes asked about value grp, x is asked for it (WANT_ASK)
	void ask_for(const ValueName &grp, int x) { value_from[grp] = x; }
	// it was asked of everyone, now if not before
	void asked_wide(uint64_t now)
	{
		if (wide_ && !t_wide)
			t_wide = now;
	}
	// node x answered about value n without it, now: a (until: how long it said n is on its way from it, of COMING;
	// straight: not passed on by another node)
	void answer(const ValueName &n, int x, PullReply a, bool straight, uint64_t until, uint64_t now);
	// none of the nodes asked first gives hope: everyone who can have what it waits for is asked
	void widen() { wide_ = true; }
	// a value it waits for of its step is at a dead end, now: its state cannot go on
	void stuck_at(uint64_t now)
	{
		stuck_ = true;
		t_unusable = now;
	}
	// The last pull of value t's pieces (from PiecePull::node) has had its time, with `missing` of its pieces missing
	// now (INT32_MAX: none came) and came_from_it whether pieces came from that node: true when it is pulled from that
	// node once more. None came from it: of a value nothing of which had come (pulled whole), the pull may have been
	// lost, and from that node once more, which costs a datagram, not a copy (a node whose answer is still on its link
	// up says that it is coming, and does not send it again); none after that either, in as long again: the node is
	// gone, or busier than its last answer showed, and from the next. Of a value of which pieces came, from the next
	// at once: it is pulled only the pieces missing. Pieces came of it since, from that node too: the rest from it,
	// not from another.
	bool last_pull_over(const ValueName &t, int missing, bool came_from_it);
	// every node that can have value t was pulled from: from the first again, and asked about as of everyone
	void round_done(const ValueName &t);
	// value t's pieces are pulled from node x now, `missing` of them missing (again: from that node once more)
	void pulling_from(const ValueName &t, int x, bool again, int missing, uint64_t now);
	// value t was asked of node x, of those that hold it (BulkPulling::checkpoint_asked)
	void tried(const ValueName &t, int x) { pulls[t].tried.insert(x); }
	// the pieces of value t that came go: its pull with them
	void pieces_dropped(const ValueName &t) { pulls.erase(t); }

private:
	friend struct ::ProtocolTest;
	// what it waited for is no longer what it waits for
	void unblock(uint64_t now, const Settings &set, const IncomingValues &incoming);

	std::vector<ValueName> block;
	uint64_t t_block = 0;
	bool asked_made_ = false;
	// kept from one wait to the next (of what came, not of what is waited for): when a value of each kind last
	// came (a partial sum or sum by its all-reduce, any other by its name)
	std::map<ValueName, uint64_t> last_in;
	std::map<ValueName, MissingValue> missing_;
	uint64_t t_no = 0;		// when the answers last changed: a dead end waits for them to settle
	std::map<ValueName, PiecePull> pulls;	// by the name pulled as (pulled_as); kept while it still comes
	std::map<ValueName, int> value_from;	// by value (an all-reduce's partial sums as one: ValueRoles::group), the node
						// last asked for it (WANT_ASK); the others are asked only to say (WANT_SAY)
	bool wide_ = false;
	uint64_t t_wide = 0;
	bool stuck_ = false;
	uint64_t t_unusable = 0;
};

}	// namespace protocol
