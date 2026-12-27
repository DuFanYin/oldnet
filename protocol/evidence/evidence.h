// Evidence (spec: Evidence): what this endpoint has heard from each other endpoint, and from that which of them is
// fresh, quiet or absent. Per endpoint: its stamps and its echo, what it said of itself and of its lane, and the asks
// it has not answered.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "protocol/base/settings.h"
#include "protocol/evidence/choice.h"
#include "protocol/transport/datagram.h"

namespace protocol {

struct Entry {
	uint64_t asked = 0;	// stamp of the earliest ask to it that is not answered (0: none)
	uint64_t last_ask = 0;	// stamp of the latest ask to it (0: never asked)
	uint32_t asks_since = 0;	// asks after `asked`: the retry interval doubles with each (backoff)
	int32_t turn = -1;	// the requester it last spoke of in its turn (Datagram::requests; -1: none yet)
	// the latest stamp of this endpoint it echoed: a time on this endpoint's clock, in its life (0: none)
	uint64_t echo = 0;
	Stamp stamp;		// its own stamp in the datagram that carried that echo
	Stamp theirs;		// its latest stamp heard, which is echoed back to it
	Self self;
	Section said;		// what it said of its lane, for the request it computes; a requester's: its request
	// when it is next checked for a change by time alone (Evidence::turned; 0: not scheduled)
	uint64_t turns_at = 0;
};

// What a heard datagram changed in what is known of its sender (Evidence::heard), as a reader of the evidence sees it.
// It speaks of what stands and is believed (fresh): a datagram that makes a node fresh again changes what the node
// says, whether in the same words or not. Never less than what changed; more, where telling exactly would cost what it
// saves.
struct Change {
	bool stands = false;	// what it says of itself is later than what stood, and came with an echo
	// ... and differs from what was believed of it: its shard, whether it is loaded, what its storage holds
	bool self = false;
	bool lane = false;	// what it says of its lane, the request or its record, differs from what was believed
	bool answers = false;	// whether it answers (fresh and not quiet) changed
	bool life = false;	// it is in a later life: nothing that was left with it waits there any more
	explicit operator bool() const { return stands; }
};

// An endpoint is heard only through its echo of this endpoint's stamp: what it said is at most as old as the echo, a
// bound this endpoint knows.
// - fresh: the echo is within the timeout; what it said is believed.
// - absent: asked and not answered for the timeout, the one duration that judges a fault. An endpoint is asked by a
//   datagram that asks for an answer, and has answered once it echoes that datagram's stamp or a later one.
// - quiet: not answered for a few times what an answer takes (Timing::quiet_after); no value is asked of it meanwhile.
// An ask not answered is repeated with backoff, the interval doubling each time, so that the loss of a datagram or two
// makes no node absent. A node neither fresh nor absent says nothing either way: a value it may hold is neither counted
// on nor counted lost.
//
// What a node says before it echoes anything (the first this endpoint hears of it) is kept as it said it, of unknown
// age, until a datagram with an echo comes: a hint of whom to ask, never evidence. An echo is a time on this endpoint's
// clock only within its life (Stamp): an echo of a stamp of another life counts as none.
class Evidence {
public:
	// nominal: a link's condition by its profile; nodes: how many there are (an endpoint from that number up is a
	// requester)
	Evidence(const Timing &times, const Link &nominal, int32_t nodes) : times(times), timeout(times.timeout), poll(times.poll), nodes(nodes), nominal(nominal) {}
	const Timing times;
	const uint64_t timeout, poll;	// poll: how long what a node said of itself stands before it is asked again
	const int32_t nodes;
	std::map<int32_t, Entry> seen;
	Life life;		// this endpoint's own (a requester has none)
	uint64_t born = 0;	// when its process started, on its clock
	void begins(uint64_t t, const Life &in)	// the process starts
	{
		born = t;
		life = in;
	}
	// its stamp for a datagram it sends now: each later than the one before (its clock: the time)
	Stamp stamps(uint64_t now)
	{
		stamped_ = std::max(now, stamped_ + 1);
		return Stamp{ life, stamped_ };
	}
	uint64_t stamped() const { return stamped_; }	// its last stamp: whatever echoes a later one answers what it sends from now on

	// Memory budget (Node::held_most), per endpoint heard of: its entry in the map; its place in `turns`; its place
	// in `repeats` or `absent_`; and, for the weights its storage holds beyond the layout's, one bit per shard.
	// Counted for every node, and for the requesters whose word is kept (Terms::requesters_heard), each with one
	// request.
	static constexpr uint64_t entry_held = 212 + 8 + 2 * 48;
	static_assert(sizeof(Entry) <= 212);
	static uint64_t held_most(const Layout &layout, const Terms &t)
	{
		const uint64_t weights = ((uint64_t)layout.S + 7) / 8;
		return (uint64_t)layout.N * (entry_held + weights) + (uint64_t)t.requesters_heard * entry_held;
	}

	// Clears d's echo unless it is of this endpoint's life. An echo of an earlier life was on its way since before
	// this process began. An echo of another life that is not earlier means this node's storage was wiped and the
	// others heard an earlier process with its incarnation or a later one (wiped).
	void own_echo(Datagram &d) const
	{
		if (d.echo.life != life)
			d.echo = Stamp{};
	}

	bool fresh(int32_t x, uint64_t now) const
	{
		auto it = seen.find(x);
		return it != seen.end() && fresh(it->second, now);
	}
	bool fresh(const Entry &e, uint64_t now) const { return within(e.echo, now); }
	bool absent(int32_t x, uint64_t now) const
	{
		auto it = seen.find(x);
		return it != seen.end() && time_unanswered(it->second, now) > timeout;
	}
	bool quiet(int32_t x, uint64_t now) const
	{
		auto it = seen.find(x);
		return it != seen.end() && time_unanswered(it->second, now) > times.quiet_after(link(x));
	}
	// The condition of x's link: the profile's, for every x. Every timing that depends on the peer takes the link
	// from here, so this is the one place to change once a node measures its links.
	const Link &link(int32_t) const { return nominal; }
	const Entry *fresh_entry(int32_t x, uint64_t now) const { return fresh(x, now) ? &seen.at(x) : nullptr; }
	// x's entry if it is fresh and not quiet: a value may be asked of x by what it said.
	const Entry *answering_entry(int32_t x, uint64_t now) const { return fresh(x, now) && !quiet(x, now) ? &seen.at(x) : nullptr; }
	// x was heard, fresh or not, and is not quiet: if it said it has what is lacked, it is asked for it.
	bool to_ask(int32_t x, uint64_t now) const { return heard_of(x) && !quiet(x, now); }
	// Node x's record of request r. at_start: it computes another request or none, and would begin r from its
	// start. nullptr: nothing fresh from it.
	const LaneRecord *fresh_record(int32_t x, const RequestId &r, uint64_t now) const
	{
		const Entry *e = fresh_entry(x, now);
		return !e ? nullptr : e->said.request == r ? &e->said.rec : &at_start;
	}
	// The life node x was last heard in. What it said or gave in an earlier life says nothing of what it has in
	// this one.
	Life life_heard(int32_t x) const
	{
		auto it = seen.find(x);
		return it == seen.end() ? Life{} : it->second.theirs.life;
	}
	// Whether a word of a node (e: its entry), which came with this echo and the node's own stamp, answers what was
	// asked of it after `since`: it echoed a later stamp of this endpoint, in the life the node was last heard in.
	// An answer stands however long ago it was heard, until the node is heard to have started again (what it said
	// was of its life before). So whoever waits for the answers of many nodes, asked one after another, has them
	// all in the end; it might never have them all fresh at one time.
	static bool answers(const Entry &e, uint64_t echo, const Stamp &stamp, uint64_t since) { return echo > since && stamp.life == e.theirs.life; }
	// What node x answered of itself (Entry::self) to what it was sent after stamp `since` (0: to anything, ever;
	// nullptr: nothing yet).
	const Entry *answered(int32_t x, uint64_t since) const
	{
		auto it = seen.find(x);
		return it != seen.end() && answers(it->second, it->second.echo, it->second.stamp, since) ? &it->second : nullptr;
	}

	// Whether d echoes a stamp of another process that had this one's incarnation or a later one. Then this node's
	// storage was wiped (it gave out the incarnation again) and the others heard a process before it: the node
	// takes the incarnation after that one, which its storage must keep for its next start.
	bool wiped(const Datagram &d) { return d.echo.t != 0 && outlived(d.echo.life); }
	// The same when another node keeps a roster entry of this node with such a life (other: Roster::other_life).
	bool outlived(const Life &other)
	{
		if (other == life || other.incarnation < life.incarnation)
			return false;
		life.incarnation = other.incarnation + 1;
		return true;
	}
	// x is asked by the datagram with this stamp: from then on, until it answers, it may be judged absent.
	void asking(int32_t x, uint64_t stamp)
	{
		Entry &e = seen[x];
		const bool first = e.asked == 0, repeated = repeats.erase({ asked_again_at(x, e), x }) > 0;
		e.last_ask = stamp;
		e.asks_since = first ? 0 : e.asks_since + 1;
		if (first)
			e.asked = stamp;
		if (first || repeated)
			repeats.insert({ asked_again_at(x, e), x });
		if (first)
			turns_next(x, e);
	}
	// A requester is not asked whether it is there, as a node is: it speaks while it is there. (Asked for what it
	// holds, it is judged by that ask as any endpoint.) One that is not fresh, and of which no ask waits, is judged
	// from `now` on by whether it speaks again.
	void judge_from(int32_t x, uint64_t now)
	{
		Entry &e = seen[x];
		if (e.asked == 0 && !fresh(x, now)) {
			e.asked = now;
			turns_next(x, e);
		}
	}
	// Forgets the absent requesters: everything kept of one is erased, its place in `repeats` with its entry. This
	// is the only place an entry is erased. gone(x) is called for each.
	template <class Gone> void forget_absent_requesters(uint64_t now, Gone gone)
	{
		for (auto it = seen.lower_bound(nodes); it != seen.end();) {
			const int32_t x = it->first;
			judge_from(x, now);
			if (absent(x, now)) {
				repeats.erase({ asked_again_at(x, it->second), x });
				it = seen.erase(it);
				gone(x);
			} else
				++it;
		}
	}
	// Call before heard(d). Whether d answers an ask by which its sender was judged absent, in the life the sender
	// had then: so the network was cut, and the sender's process had not stopped. Returns the time on this
	// endpoint's clock that the sender had last echoed before d: a datagram sent then reached it and its answer
	// came back, so the network was not cut until then (0: it had echoed nothing yet). nullopt: d refutes no
	// absence.
	std::optional<uint64_t> refutes_absence(const Datagram &d, uint64_t now) const
	{
		auto it = seen.find(d.from);
		if (it == seen.end())
			return std::nullopt;
		const Entry &e = it->second;
		if (e.asked != 0 && d.echo.t >= e.asked && time_unanswered(e, now) > timeout && e.theirs.t != 0 && e.theirs.life == d.stamp.life)
			return e.echo;
		return std::nullopt;
	}
	// A datagram from d.from is heard at `now`; own_echo(d) must have been called. Of what the sender says of
	// itself and of its lane, the newest by its echo (then by its own stamp) stands. An echo of an ask's stamp, or
	// of a later one, answers the ask; an ask sent after the echoed stamp stays unanswered. Returns what changed in
	// what is known of the sender.
	Change heard(const Datagram &d, uint64_t now)
	{
		Entry &e = seen[d.from];
		Change c;
		const bool answered = within(e.echo, now) && time_unanswered(e, now) <= times.quiet_after(link(d.from));
		c.life = e.theirs.t != 0 && d.stamp.life != e.theirs.life && d.stamp > e.theirs;
		e.theirs = std::max(e.theirs, d.stamp);
		if (e.asked != 0 && d.echo.t >= e.asked) {
			// An ask sent after the echoed one has no answer yet. It becomes the earliest unanswered, and
			// asks_since stays, so the next ask comes as long after it as it would have with no answer at
			// all: otherwise a node that answers later than an answer takes would be asked again at the
			// shortest interval for ever, by every node that asks it.
			answered_ask(d.from, e);
			e.asked = e.last_ask > d.echo.t ? e.last_ask : 0;
			if (e.asked != 0)
				repeats.insert({ asked_again_at(d.from, e), d.from });
			else
				e.asks_since = 0;
		}
		// with no echo it is a hint, taken only until a datagram with an echo has come
		if (d.echo.t == 0 ? e.echo == 0 && d.stamp > e.stamp : d.echo.t > e.echo || (d.echo.t == e.echo && d.stamp > e.stamp)) {
			const Self &was = e.self, &is = d.self;
			c.lane = !within(e.echo, now) || e.said != d.section;
			c.self = !within(e.echo, now) || was.shard != is.shard || was.loaded != is.loaded || was.storage != is.storage;
			e.echo = d.echo.t;
			e.stamp = d.stamp;
			e.self = d.self;
			e.said = d.section;
			if (!d.requests.empty())
				e.turn = d.requests.front().request.requester;
			c.stands = d.echo.t != 0;
		}
		c.answers = answered != (within(e.echo, now) && time_unanswered(e, now) <= times.quiet_after(link(d.from)));
		turns_next(d.from, e);
		return c;
	}
	// The endpoints whose fresh, quiet or absent may have changed by time alone since the last call, with no word
	// from them: one fresh no more (its word a timeout old), one quiet, one absent. With what heard and
	// forget_absences report, that is every change of fresh, quiet and absent: whoever keeps a result computed from
	// them recomputes it for these endpoints, and for no other. Never fewer than changed; more, where one said the
	// same again meanwhile.
	std::vector<int32_t> turned(uint64_t now)
	{
		std::vector<int32_t> out;
		looked = now;
		while (!turns.empty() && turns.begin()->first <= now) {
			const int32_t x = turns.begin()->second;
			turns.erase(turns.begin());
			auto it = seen.find(x);
			if (it == seen.end())
				continue;	// (a requester forgotten)
			it->second.turns_at = 0;
			turns_next(x, it->second);
			if (x < nodes && time_unanswered(it->second, now) > timeout) {
				repeats.erase({ asked_again_at(x, it->second), x });
				absent_.insert({ it->second.asked, x });
			}
			out.push_back(x);
		}
		return out;
	}
	// Voids the absences that a cut of the network may have had a part in: those nodes are as if never asked.
	// connected_until: the network was not cut until then (refutes_absence). A node whose timeout had run out by
	// then was silent that long while others answered, and stays absent. Returns the nodes whose absence was
	// voided.
	std::vector<int32_t> forget_absences(uint64_t now, uint64_t connected_until)
	{
		// voided: asked from then on, and not answered
		const uint64_t since = connected_until > timeout ? connected_until - timeout : 0;
		std::set<int32_t> silent;
		for (auto a = absent_.lower_bound({ since, 0 }); a != absent_.end(); ++a)
			silent.insert(a->second);
		// ... and those that became absent since the last turned()
		for (auto t = turns.begin(); t != turns.end() && t->first <= now; ++t)
			if (t->second < nodes && absent(t->second, now) && seen.at(t->second).asked >= since)
				silent.insert(t->second);
		for (int32_t x : silent) {
			Entry &e = seen.at(x);
			answered_ask(x, e);
			e.asked = e.last_ask = 0;
			e.asks_since = 0;
		}
		return { silent.begin(), silent.end() };
	}
	// Repeats the unanswered asks that are due (backoff: each interval twice the one before). An absent endpoint is
	// asked no more on its own account: a value asked of it, or its turn, asks it. ask(x): the caller asks x about
	// itself by a datagram, and reports it with asking().
	template <class Ask> void repeat_unanswered_asks(uint64_t now, Ask ask)
	{
		std::set<int32_t> due;
		for (auto r = repeats.begin(); r != repeats.end() && r->first <= now; ++r)
			due.insert(r->second);
		for (int32_t x : due)
			if (const Entry &e = seen.at(x); time_unanswered(e, now) <= timeout)
				ask(x);
			else {	// absent; a requester (turned() already took an absent node out of `repeats`)
				repeats.erase({ asked_again_at(x, e), x });
				if (x < nodes)
					absent_.insert({ e.asked, x });
			}
	}
	// Whether it is time to ask x about itself: it was never asked; or its ask is unanswered and the backoff
	// interval is past (a timeout at most, so an absent node is still asked, and heard when it is back); or it
	// answered, a poll period ago (what it says may have changed).
	bool ask_due(int32_t x, uint64_t now) const { return ask_due_at(x) <= now; }
	uint64_t ask_due_at(int32_t x) const	// when that is, as things stand (0: never asked)
	{
		auto it = seen.find(x);
		if (it == seen.end() || it->second.last_ask == 0)
			return 0;
		const Entry &e = it->second;
		return e.asked != 0 ? asked_again_at(x, e) : e.last_ask + poll;
	}
	// x has sent this endpoint something (a requester's address comes with it).
	bool heard_of(int32_t x) const
	{
		auto it = seen.find(x);
		return it != seen.end() && it->second.theirs.t != 0;
	}
	Stamp echo_for(int32_t x) const
	{
		auto it = seen.find(x);
		return it == seen.end() ? Stamp{} : it->second.theirs;
	}
	// Picks one of the candidates xs (in the layout's order; the asker is not among them) with a Choice. kind_of(x,
	// entry) gives the kind of a candidate that answers (0: not taken; the greatest kind wins). The asker's own
	// (its counterpart, Placement::counterpart; -1: none), when it says nothing fresh and is not quiet, has the
	// kind own_silent. Preferring the own makes the askers of a value each ask a different node, so that no node's
	// uplink carries the value twice while another's is idle.
	//
	// Among nodes of one kind the order is the layout's, never how far their records say each is: a record is as
	// old as its node's last datagram, and comparing records would rank the nodes by how recently each was heard.
	template <class KindOf>
	Classified classified(const std::vector<int32_t> &xs, uint64_t now, KindOf kind_of, int32_t asked_last, uint32_t turn,
			      int32_t own = -1, int own_silent = 0) const
	{
		Choice c(asked_last, own);
		for (int32_t x : xs)
			if (const Entry *e = answering_entry(x, now); e || (x == own && !quiet(x, now)))
				c.add(x, e ? kind_of(x, *e) : own_silent);
		return c.take(turn);
	}
	// The candidate a value is asked of next, round-robin (NextInTurn), whatever kind each is: the one after
	// `last`, the node the value was last asked of, in the candidates' order; with none asked yet, or `last` no
	// longer a candidate, `hint` (a node likely to hold the value) if it is a candidate, else the one at index
	// `turn`.
	//
	// The cursor is the value's own: it goes by whom this value was asked of, not by when each node was last asked
	// anything (a node asked for other values meanwhile would never be due for this one), nor by what each said,
	// which may change with every answer. So every candidate is asked for the value once per round. Only whether it
	// answers is the node's: a quiet one is passed over until an ask of it is due (ask_due). -1: none answers and
	// none is due.
	int32_t next_in_turn(const std::vector<int32_t> &xs, uint64_t now, uint32_t turn, int32_t last, int32_t hint) const
	{
		NextInTurn next(last, hint, turn, xs.size());
		for (int32_t x : xs)
			next.add(x, !quiet(x, now) || ask_due(x, now));
		return next.take();
	}
private:
	uint64_t stamped_ = 0;	// its last stamp (stamps)
	const Link nominal;
	// repeats: the endpoints with an unanswered ask, by when each is asked again, until it is absent. absent_: the
	// nodes that are absent as of the last turned(), by Entry::asked.
	std::set<std::pair<uint64_t, int32_t>> repeats;
	std::set<std::pair<uint64_t, int32_t>> absent_;
	uint64_t asked_again_at(int32_t x, const Entry &e) const { return e.last_ask + ask_interval(x, e); }
	// call before e's asks change: its place in repeats or absent_ goes
	void answered_ask(int32_t x, const Entry &e)
	{
		if (!repeats.erase({ asked_again_at(x, e), x }))
			absent_.erase({ e.asked, x });
	}
	// turns: when each endpoint is next checked for a change by time alone (Entry::turns_at), the earliest first.
	// looked: the time of the last turned().
	std::set<std::pair<uint64_t, int32_t>> turns;
	uint64_t looked = 0;

	// e, the entry of endpoint x, changed: schedules the next time after `looked` at which its fresh, quiet or
	// absent changes by time alone, as it stands now (its echo a timeout old; its earliest unanswered ask old
	// enough to make it quiet, then absent). An earlier time already scheduled stays: checked then, the entry is
	// found as it is.
	void turns_next(int32_t x, Entry &e)
	{
		uint64_t t = 0;
		auto after = [&](uint64_t from, uint64_t span) {
			if (const uint64_t at = from + span + 1; from != 0 && at > looked && (t == 0 || at < t))
				t = at;
		};
		after(e.echo, timeout);
		after(e.asked, times.quiet_after(link(x)));
		after(e.asked, timeout);
		if (t == 0 || (e.turns_at != 0 && e.turns_at <= t))
			return;
		if (e.turns_at != 0)
			turns.erase({ e.turns_at, x });
		e.turns_at = t;
		turns.insert({ t, x });
	}

	// Whether an echo is within the timeout, so that what came with it is believed. The echo of a stamp given at
	// this very time may be a little past `now`: no two stamps are the same.
	bool within(uint64_t echo, uint64_t now) const { return echo != 0 && now <= echo + timeout; }
	// how long e's earliest unanswered ask has waited (0: it has none)
	uint64_t time_unanswered(const Entry &e, uint64_t now) const { return e.asked != 0 && now > e.asked ? now - e.asked : 0; }
	// The interval from its latest ask to the next: what an answer takes (Timing::ask_again), doubled with each
	// repeat, a timeout at most.
	uint64_t ask_interval(int32_t x, const Entry &e) const { return std::min(times.ask_again(link(x)) << std::min<uint32_t>(e.asks_since, 20), timeout); }
};

}	// namespace protocol
