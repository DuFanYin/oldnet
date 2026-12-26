// What a node has heard of the others (the spec's world w, as one node sees it). A node is heard only through its
// echo of this node's stamp: what it said is as old as the echo at most, a bound the node knows. It is believed (fresh)
// while that bound is within the timeout. It is asked by a datagram that asks for an answer, and has answered once it
// echoes that datagram's stamp or a later one: absent, asked and not answered for the timeout, the one time that judges a
// fault; quiet, not answered for a few times what an answer takes (no value is asked of it meanwhile). An ask not
// answered is asked again, twice as long after each, so that no loss of a datagram or two makes a node absent. Neither
// fresh nor absent, a node says nothing either way: a value it may hold is not counted on, nor counted lost. What a
// node says before it echoes anything (the first this node hears of it) is kept as it said it, of an age not known, until
// a datagram with an echo comes: a hint of whom to ask, never evidence. An echo is of this endpoint's clock only in its
// life (Stamp): one of a stamp of another life is none.
// And of each node, how long ago it was last known alive (alive_at), whoever heard it: a node's own word that echoes this
// one's stamp was said after it, so the node was there then; a word of another's that echoes a stamp and tells that a
// node was alive so long before it was said (Datagram::ago), so was that node, so long before the stamp. Of all, the
// latest. It is never later than the truth, however long a datagram was on its way: a node that stopped is known alive
// by no one later than it was, and is gone to every one a timeout after (gone). A word with no echo says nothing of when.
// Who hears no one judges no one: an endpoint cut off, or whose process stopped, has every other grow old at once, and
// heard again it has word of them one after another. So a timeout is of the time since when it hears others (hears_since).
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "protocol/transport/datagram.h"
#include "protocol/base/settings.h"

namespace protocol {

struct Entry {
	uint64_t asked = 0;	// the stamp of the earliest ask of it not answered (0: none)
	uint64_t last_ask = 0;	// ... of the latest ask of it (0: never asked)
	uint32_t asks_since = 0;	// asks after `asked`: the next comes twice as long after as the one before
	int32_t turn = -1;	// the requester it spoke of in its turn last (Datagram::requests; -1: of none yet)
	int32_t spoke = -1;	// ... and this node to it
	uint64_t echo = 0;	// the latest of this node's stamps it echoed, its clock in its life (0: none)
	Stamp stamp;		// ... its own stamp in that datagram
	Stamp theirs;		// its latest stamp heard: echoed back to it
	Self self;
	Section said;		// of its lane; a requester's: of its request
	uint64_t turns_at = 0;	// when what is believed of it is next looked at for time alone (Evidence::turned; 0: not)
};

// What a datagram heard changed of what is known of its sender (Evidence::heard), as whoever reads the evidence sees
// it: said of what stands and is believed (fresh), so one that makes a node believed again changes what it says, in
// the same words or not. Never less than changed (more, where telling would cost what it saves)
struct Change {
	bool stands = false;	// what it says of itself is later than what stood, and has an echo
	bool self = false;	// ... and is other than what was believed of it: its shard, what it loaded, the role, whether it
				// can be spared, the coordinator it follows
	bool lane = false;	// what it says of its lane, told or record, is other than was believed
	bool answers = false;	// whether it answers (fresh, and not quiet) is other than it was
	bool life = false;	// it is in a later life: nothing left with it waits there
	explicit operator bool() const { return stands; }
};

// one of the candidates a classifier takes for something (Evidence::classified), and the kind it is of
struct Classified {
	int32_t node = -1;	// (-1: none)
	int kind = 0;
};
// ... found by going through them once: each is added, in their order, with its kind (0: nothing); taken is one of the
// greatest (Evidence::classified says which)
class Choice {
public:
	// asked_last: the node asked last; own: the asker's own (-1: none)
	Choice(int32_t asked_last, int32_t own) : asked_last(asked_last), own(own) {}
	void add(int32_t x, int of)
	{
		if (of == 0 || of < kind)
			return;
		if (of > kind) {
			kind = of;
			last_is_one = false;
			best.clear();
		}
		last_is_one = last_is_one || x == asked_last;
		best.push_back(x);
	}
	Classified take(uint32_t turn) const
	{
		if (best.empty())
			return { -1, kind };
		return { last_is_one ? asked_last : std::find(best.begin(), best.end(), own) != best.end() ? own : best[turn % best.size()], kind };
	}
	// ... or, where neither is, the one of them that gives the asker the least now (gives(x)), of those alike the first from
	// turn on
	template <class Gives> Classified take(uint32_t turn, Gives &&gives) const
	{
		Classified c = take(turn);
		if (c.node < 0 || c.node == asked_last || c.node == own)
			return c;
		for (size_t k = 1; k < best.size(); k++)
			if (const int32_t x = best[(turn + k) % best.size()]; gives(x) < gives(c.node))
				c.node = x;
		return c;
	}

private:
	const int32_t asked_last, own;
	int kind = 0;
	bool last_is_one = false;	// the node asked last is of the kind taken
	std::vector<int32_t> best;	// those of that kind
};
// The one after another in the candidates' order, round to the first again (Evidence::next_in_turn), found by going
// through them once: each is added, in their order, with whether it may be asked
class NextInTurn {
public:
	// after `last`; `last` none of them: from `hint` on; nor that: from the one at `turn` of the n
	NextInTurn(int32_t last, int32_t hint, uint32_t turn, size_t n) : last(last), hint(hint), at(n ? turn % n : 0) {}
	void add(int32_t x, bool ok)
	{
		seen_hint = seen_hint || x == hint;
		if (ok) {
			keep(first, x);
			if (seen_last)
				keep(after_last, x);
			if (seen_hint)
				keep(from_hint, x);
			if (i >= at)
				keep(from_turn, x);
		}
		seen_last = seen_last || x == last;
		i++;
	}
	int32_t take() const	// (-1: none may be asked)
	{
		const int32_t x = seen_last ? after_last : seen_hint ? from_hint : from_turn;
		return x >= 0 ? x : first;
	}

private:
	const int32_t last, hint;
	const size_t at;
	size_t i = 0;
	bool seen_last = false, seen_hint = false;
	int32_t first = -1, after_last = -1, from_hint = -1, from_turn = -1;
	static void keep(int32_t &of, int32_t x) { of = of < 0 ? x : of; }
};

class Evidence {
public:
	// times: the timetable; nominal: the condition of a link by its profile; nodes: how many, an endpoint from there on a
	// requester
	Evidence(const Timing &times, const Link &nominal, int32_t nodes)
		: times(times), timeout(times.timeout), poll(times.poll), silence(times.poll + times.quiet_after(nominal)), nodes(nodes),
		  alive_((size_t)nodes), taken_gone_((size_t)nodes), nominal(nominal)
	{
		for (int32_t x = 0; x < nodes; x++)	// (none is gone before a timeout)
			stays_.insert({ timeout, x });
	}
	const Timing times;
	const uint64_t timeout, poll;	// (the timetable's: how long what a node said of itself stands before it is asked again)
	// With nothing heard this long it is this endpoint that hears no one: who speaks the least often, a requester, does
	// once a poll period, and its word is as late as an answer may be. (The oldest of the times the nodes were known alive,
	// with nothing amiss, and this together are within the timeout: none is taken as gone before the silence is seen)
	const uint64_t silence;
	const int32_t nodes;
	std::map<int32_t, Entry> seen;
	Life life;		// this endpoint's (a requester's: none)
	uint64_t born = 0;	// ... when it began, of its clock
	uint64_t hears_since = 0;	// ... since when it hears others: the first word with an echo, of all or after a silence

	// What a node keeps here at most, as its budget counts it (Node::held_most): of each endpoint it heard of, its entry
	// in the map, its place among the times at which what is believed of one is looked at again (a set's: turned), and
	// among those asked and not answered, or those taken as absent (a set's: repeats, absent_);
	// of the weights its storage holds besides the layout's, a bit a shard. Of every node, and of the requesters it
	// keeps the word of (Terms::requesters_heard), each of one request. Of every node besides, when it was last known
	// alive, whether it was taken as gone at the last look, and its place among those that were or those that were not
	// (a set's: went)
	static constexpr uint64_t entry_held = 216 + 8 + 2 * 48, alive_held = 8 + 1 + 48;
	static_assert(sizeof(Entry) <= 216);
	static uint64_t held_most(const Layout &layout, const Terms &t)
	{
		const uint64_t weights = ((uint64_t)layout.S + 7) / 8;
		return (uint64_t)layout.N * (alive_held + entry_held + weights) + (uint64_t)t.requesters_heard * entry_held;
	}

	// d's echo as this endpoint takes it: of its life, else none (of an earlier life, it was on its way since the process
	// began; of another not earlier, the node's storage was wiped and the others heard a process before it with its
	// incarnation or a later one: Node::message)
	void own_echo(Datagram &d) const
	{
		if (d.echo.life != life)
			d.echo = Stamp{};
	}

	// ---- how long ago each node was last known alive
	// node x was alive then or later, of this endpoint's clock (0: not known)
	uint64_t alive_at(int32_t x) const { return alive_[(size_t)x]; }
	// this endpoint hears others: a word with an echo came, any endpoint's, less than a silence ago
	bool hears(uint64_t now) const { return heard_at_ != 0 && now - std::min(now, heard_at_) < silence; }
	// it was not known alive for a timeout, all of it since this endpoint hears others; while it hears none, no node is
	bool gone(int32_t x, uint64_t now) const { return hears(now) && now - std::min(now, std::max(alive_at(x), hears_since)) >= timeout; }
	// Whether a node is gone turns by time alone, and back once it is known alive later than it was. What is made of it
	// (who is paired with whom: Graph::gone) is made again for the nodes whose turn this gives, since the last call,
	// and for no other; taken_gone: as it was then. A node not gone is looked at when its timeout would have run out by
	// what was known of it as it was put there: known alive since, it is put on to when it runs out now. While this
	// endpoint hears no one what it took stands, and hearing again it takes none as gone until a timeout from then
	bool taken_gone(int32_t x) const { return taken_gone_[(size_t)x] != 0; }
	std::vector<int32_t> went(uint64_t now)
	{
		std::vector<int32_t> out;
		if (!hears(now))
			return out;
		const auto stays = [&](int32_t x) {
			taken_gone_[(size_t)x] = 0;
			stays_.insert({ std::max(alive_at(x), hears_since) + timeout, x });
			out.push_back(x);
		};
		if (judged_since_ != hears_since) {	// it hears again
			judged_since_ = hears_since;
			for (int32_t x : std::exchange(went_, {}))
				stays(x);
		}
		for (int32_t x : std::exchange(back_, {}))
			if (taken_gone_[(size_t)x] && !gone(x, now)) {
				went_.erase(x);
				stays(x);
			}
		while (!stays_.empty() && stays_.begin()->first <= now) {
			const int32_t x = stays_.begin()->second;
			stays_.erase(stays_.begin());
			if (const uint64_t at = std::max(alive_at(x), hears_since) + timeout; at > now)
				stays_.insert({ at, x });
			else {
				taken_gone_[(size_t)x] = 1;
				went_.insert(x);
				out.push_back(x);
			}
		}
		return out;
	}
	// the column a datagram tells: of the nodes from `from` on, as many as one has room for (own: this node, alive now).
	// How long ago it was, whether this endpoint heard others meanwhile or not
	std::vector<uint8_t> ago(int32_t from, int32_t own, uint64_t now) const
	{
		std::vector<uint8_t> out;
		for (int32_t x = from; x < nodes && out.size() < ago_most; x++) {
			const uint64_t at = x == own ? now : alive_at(x), units = at ? (now - std::min(now, at) + ago_unit - 1) / ago_unit : ago_unknown;
			out.push_back((uint8_t)std::min<uint64_t>(units, ago_unknown));
		}
		return out;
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
	// The condition of the link to x: the profile's, to every one. (The one place that will say otherwise, once a node
	// measures its links: every number of the timetable that goes by the peer is asked with this)
	const Link &link(int32_t) const { return nominal; }
	const Entry *fresh_entry(int32_t x, uint64_t now) const { return fresh(x, now) ? &seen.at(x) : nullptr; }
	// ... and it answers: one a value is asked of by what it said
	const Entry *answering_entry(int32_t x, uint64_t now) const { return fresh(x, now) && !quiet(x, now) ? &seen.at(x) : nullptr; }
	// node x's record of request r (at_start: what it said is of another, so it is not told of this one yet; none: it said
	// nothing fresh)
	const LaneRecord *fresh_record(int32_t x, const RequestId &r, uint64_t now) const
	{
		const Entry *e = fresh_entry(x, now);
		return !e ? nullptr : e->said.told.request() == r ? &e->said.rec : &at_start;
	}
	// the life node x was last heard in: what it said or gave in one before says nothing of what it has in this one
	Life life_heard(int32_t x) const
	{
		auto it = seen.find(x);
		return it == seen.end() ? Life{} : it->second.theirs.life;
	}
	// A word of a node's (e: its entry), which came with this echo and its own stamp, answers what was asked of it
	// after `since`: it echoed a later stamp of this node's, in the life the node was last heard in. An answer stands
	// however long ago it was heard, until the node is heard to have started again: what it said then was of its life
	// before. So whoever waits for the answers of many nodes, asked one after the other, has them all in the end; that
	// they are all fresh at one time it might never have
	static bool answers(const Entry &e, uint64_t echo, const Stamp &stamp, uint64_t since) { return echo > since && stamp.life == e.theirs.life; }
	// what node x answered of itself (Entry::self), to anything it was ever asked (none: nothing yet)
	const Entry *answered(int32_t x) const
	{
		auto it = seen.find(x);
		return it != seen.end() && answers(it->second, it->second.echo, it->second.stamp, 0) ? &it->second : nullptr;
	}
	// every node but `but` is absent, or fresh: asked, each has given its answer
	bool settled_on(int32_t but, uint64_t now) const
	{
		return all_nodes(but, now, [](const Entry &) { return true; });
	}
	// ... and none, by what it said of its lane, still computes request r: each was told that it is done, or of a later one
	bool settled_over(const RequestId &r, int32_t but, uint64_t now) const
	{
		return all_nodes(but, now, [&](const Entry &e) { return !(e.said.told.live() && e.said.told.request() == r); });
	}

	// An echo of another process's stamp, of this one's incarnation or a later one: its storage was wiped (it gave the
	// incarnation again), and the others heard a process before it. It takes the incarnation after, which its storage
	// is to keep for its next start: whether it did
	bool wiped(const Datagram &d) { return d.echo.t != 0 && outlived(d.echo.life); }
	// ... or another keeps an entry of this node, of such a life (Roster::other_life): the same
	bool outlived(const Life &other)
	{
		if (other == life || other.incarnation < life.incarnation)
			return false;
		life.incarnation = other.incarnation + 1;
		return true;
	}
	// x is asked, by the datagram of this stamp: it may be judged absent from then, until it answers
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
	// a requester is not asked (it speaks while it is there): one not heard lately is judged from now on by whether it
	// speaks again
	void judge_from(int32_t x, uint64_t now)
	{
		Entry &e = seen[x];
		if (e.asked == 0 && !fresh(x, now)) {
			e.asked = now;
			turns_next(x, e);
		}
	}
	// The requesters taken as absent are known no more, but those keep(x) says to: all that is kept of one goes, its
	// place among those asked and not answered with its entry (the one place an entry goes)
	template <class Keep> void forget_absent_requesters(uint64_t now, Keep keep)
	{
		for (auto it = seen.lower_bound(nodes); it != seen.end();) {
			const int32_t x = it->first;
			judge_from(x, now);
			if (absent(x, now) && !keep(x)) {
				repeats.erase({ asked_again_at(x, it->second), x });
				it = seen.erase(it);
			} else
				++it;
		}
	}
	// d, not heard yet (heard), answers an ask its sender was taken as absent by, in the life it had: the network was cut,
	// its process was not gone. What it gives: the time of this endpoint's clock its sender echoed last before; a
	// datagram sent then came there and its answer back, so the network was not cut until then (0: no echo of it yet)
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
	// a datagram heard of d.from at `now`, its echo this endpoint's (own_echo): of what it says of itself and of its
	// lane, the newest by its echo (then its own stamp) stands; an echo of an ask's stamp or a later one answers the ask
	// (one sent after it stands). What it changed of what is known of its sender (Change)
	Change heard(const Datagram &d, uint64_t now)
	{
		Entry &e = seen[d.from];
		const bool node = d.from < nodes;
		Change c;
		const bool answered = within(e.echo, now) && time_unanswered(e, now) <= times.quiet_after(link(d.from));
		c.life = e.theirs.t != 0 && d.stamp.life != e.theirs.life && d.stamp > e.theirs;
		e.theirs = std::max(e.theirs, d.stamp);
		if (d.echo.t != 0) {
			if (!hears(now))
				hears_since = now;
			heard_at_ = now;
		}
		if (d.echo.t != 0 && node) {
			known_alive(d.from, d.echo.t);
			for (size_t k = 0; k < d.ago.size(); k++)
				if (const uint64_t before = d.ago[k] * ago_unit; d.ago[k] != ago_unknown && before < d.echo.t)
					known_alive(d.ago_from + (int32_t)k, d.echo.t - before);
		}
		if (e.asked != 0 && d.echo.t >= e.asked) {
			// an ask sent after the one echoed has no answer yet: it is the earliest unanswered, and the next comes as
			// long after it as it would have with no answer at all (a node that answers later than an answer takes
			// would else be asked again at the shortest interval for ever, by every node that asks it)
			answered_ask(d.from, e);
			e.asked = e.last_ask > d.echo.t ? e.last_ask : 0;
			if (e.asked != 0)
				repeats.insert({ asked_again_at(d.from, e), d.from });
			else
				e.asks_since = 0;
		}
		// (with no echo, a hint: until one comes with one)
		if (d.echo.t == 0 ? e.echo == 0 && d.stamp > e.stamp : d.echo.t > e.echo || (d.echo.t == e.echo && d.stamp > e.stamp)) {
			const Self &was = e.self, &is = d.self;
			c.lane = !within(e.echo, now) || e.said != d.section;
			c.self = !within(e.echo, now) || was.shard != is.shard || was.loaded != is.loaded || was.role != is.role ||
				 was.spare != is.spare || was.coordinator != is.coordinator || was.storage != is.storage;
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
	// The endpoints of which what is believed may have turned since the last call by time alone, none of them having
	// said a word: one believed no more (what it said a timeout old), one that answers no more
	// (quiet), one absent. With what heard and forget_absences say changed, that is every change of what fresh, quiet
	// and absent give: whoever keeps something made of them makes it again for these, and for no other.
	// Never fewer than turned (more, where one said the same again meanwhile)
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
	// The nodes taken as absent by a silence the network's cut may have had a part in are as ones never asked: what they
	// were judged by is void. connected_until: the network was not cut until then (refutes_absence); a node whose
	// timeout had run out by then was silent that long while others answered, and stays absent. 0: nothing is known of
	// when, and every one is void (a coordinator told what another decided: Node::hear_told). Them
	std::vector<int32_t> forget_absences(uint64_t now, uint64_t connected_until = 0)
	{
		const uint64_t since = connected_until > timeout ? connected_until - timeout : 0;	// (asked from then on, and not answered)
		std::set<int32_t> silent;
		for (auto a = absent_.lower_bound({ since, 0 }); a != absent_.end(); ++a)
			silent.insert(a->second);
		for (auto t = turns.begin(); t != turns.end() && t->first <= now; ++t)	// ... and that came to be since they were last looked at (turned)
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
	// The asks not answered whose next is due, each twice as long after the one before; one taken as absent is asked no
	// more by itself (a value asked of it, or its turn, asks it). ask(x): x is asked about itself by a datagram (asking)
	template <class Ask> void repeat_unanswered_asks(uint64_t now, Ask ask)
	{
		std::set<int32_t> due;
		for (auto r = repeats.begin(); r != repeats.end() && r->first <= now; ++r)
			due.insert(r->second);
		for (int32_t x : due)
			if (const Entry &e = seen.at(x); time_unanswered(e, now) <= timeout)
				ask(x);
			else {	// (a requester: a node taken as absent went as that was seen, turned)
				repeats.erase({ asked_again_at(x, e), x });
				if (x < nodes)
					absent_.insert({ e.asked, x });
			}
	}
	// it is time to ask x about itself: it was never asked; or asked and not answered, twice as long after each ask (a
	// timeout at most: so one taken as absent is asked, and heard again); or it answered, a poll period ago (what it says
	// may have changed)
	bool ask_due(int32_t x, uint64_t now) const { return ask_due_at(x) <= now; }
	uint64_t ask_due_at(int32_t x) const	// ... from when on, as it stands (0: it was never asked)
	{
		auto it = seen.find(x);
		if (it == seen.end() || it->second.last_ask == 0)
			return 0;
		const Entry &e = it->second;
		return e.asked != 0 ? asked_again_at(x, e) : e.last_ask + poll;
	}
	// the coordinator a node heard (its entry e) follows is there, as far as this one can tell: it does not take it as
	// absent, or the node heard it later than it took it so (one cut off hears of it by those that are not)
	bool follows_one_there(const Entry &e, uint64_t now) const
	{
		const int32_t c = e.self.coordinator;
		return c >= 0 && (!absent(c, now) || now - e.self.coordinator_age > seen.at(c).asked + timeout);
	}
	// it heard x: x sent it something (a requester's address comes with it)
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
	// One of the candidates xs (the asker not among them; in the layout's order) that a classifier takes for something:
	// kind_of(x, entry) gives the kind of one that answers (0: nothing; a greater before a lesser);
	// the asker's own (its counterpart by the layout, Graph::counterpart; -1: none) that says
	// nothing and is not quiet is of the kind own_silent. Of those of the greatest kind: the node asked last
	// (asked_last) while it is one of them, so that a value comes of one node; else its own, so that the askers of a value ask each another node and no node's link up carries the value
	// twice while another's is idle; without it, the one at `turn` among them: an asker whose own will do stays with it
	// whoever else it hears of, and those whose own will not are spread over the others. The order among nodes is the
	// layout's, never what their records say of how far each is next to another: a record is as old as the last datagram
	// of its node, and such a comparison would rank the nodes by how lately each was heard.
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
	// The candidate a value is asked of next, by its name, whatever each is taken for: the one after the node the value
	// was asked of last (`last`), in the candidates' order; with none asked yet, or that node a candidate no more,
	// `hint` (a node likely to hold the value) if it is a candidate, else the one at `turn`. The turn is the value's: by
	// whom it was asked of, not by when each node was last asked anything (a node asked for other values meanwhile would
	// never be due for this one), nor by what each said, which may change at every answer. So every candidate is asked
	// for the value once a turn through them all. What is the node's is whether it answers: one that does not (quiet) is
	// passed over until an ask of it is due (ask_due: twice as long after each, a timeout at most, so that one taken as
	// absent is asked, and heard again). -1: none answers and none is due
	int32_t next_in_turn(const std::vector<int32_t> &xs, uint64_t now, uint32_t turn, int32_t last, int32_t hint) const
	{
		NextInTurn next(last, hint, turn, xs.size());
		for (int32_t x : xs)
			next.add(x, !quiet(x, now) || ask_due(x, now));
		return next.take();
	}
private:
	std::vector<uint64_t> alive_;	// by node (alive_at)
	uint64_t heard_at_ = 0;		// when a word with an echo came last (hears; 0: none did)
	void known_alive(int32_t x, uint64_t at)
	{
		if (x >= nodes || at <= alive_[(size_t)x])
			return;
		alive_[(size_t)x] = at;
		if (taken_gone_[(size_t)x])
			back_.push_back(x);
	}
	// The nodes as they were taken at the last look (went): whether gone, by node; those not gone, by when each is next
	// looked at, and those gone; those gone that were known alive since, to be looked at; and since when this endpoint
	// heard others then
	std::vector<uint8_t> taken_gone_;
	std::set<std::pair<uint64_t, int32_t>> stays_;
	std::set<int32_t> went_;
	std::vector<int32_t> back_;
	uint64_t judged_since_ = 0;
	const Link nominal;
	// The endpoints asked by a datagram and not answered: by when each is asked again, until it is taken as absent; and
	// the nodes taken as absent, as of the last look (turned)
	std::set<std::pair<uint64_t, int32_t>> repeats;
	std::set<std::pair<uint64_t, int32_t>> absent_;
	uint64_t asked_again_at(int32_t x, const Entry &e) const { return e.last_ask + ask_interval(x, e); }
	void answered_ask(int32_t x, const Entry &e)	// e is about to be other: its place among them goes
	{
		if (!repeats.erase({ asked_again_at(x, e), x }))
			absent_.erase({ e.asked, x });
	}
	// when each endpoint is next looked at for time alone (Entry::turns_at), the earliest first; and the time of the
	// last look (turned)
	std::set<std::pair<uint64_t, int32_t>> turns;
	uint64_t looked = 0;

	// e, of endpoint x, is other than it was: the next time after the last look at which what is believed of it turns
	// by time alone, as it stands now (its echo a timeout old; its earliest ask unanswered past what makes it
	// quiet, and absent). An earlier time it was to be looked at stays: looked at then, it is found as it is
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

	// an echo is within the timeout: what came with it is believed (one of a stamp given at this very time may be a little
	// past it: no two are the same)
	bool within(uint64_t echo, uint64_t now) const { return echo != 0 && now <= echo + timeout; }
	// how long e's earliest ask has had no answer (0: none has none)
	uint64_t time_unanswered(const Entry &e, uint64_t now) const { return e.asked != 0 && now > e.asked ? now - e.asked : 0; }
	// from its latest ask to the next: what an answer takes, twice as long after each, a timeout at most
	uint64_t ask_interval(int32_t x, const Entry &e) const { return std::min(times.ask_again(link(x)) << std::min<uint32_t>(e.asks_since, 20), timeout); }
	template <class Said> bool all_nodes(int32_t but, uint64_t now, Said said) const
	{
		auto it = seen.begin();		// in the endpoints' order, as x goes
		for (int32_t x = 0; x < nodes; x++) {
			while (it != seen.end() && it->first < x)
				++it;
			if (x == but)
				continue;
			if (it == seen.end() || it->first != x)
				return false;	// not asked yet
			const Entry &e = it->second;
			if (within(e.echo, now) ? !said(e) : time_unanswered(e, now) <= timeout)
				return false;
		}
		return true;
	}
};

}	// namespace protocol
