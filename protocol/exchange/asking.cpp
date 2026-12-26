// One settling's asks, and the pieces that come of them.
#include "protocol/exchange/asking.h"

#include <algorithm>
#include <cstdlib>
#include <format>
#include <optional>
#include <set>

namespace protocol {

bool take_piece(Owner &o, const Piece &p, int32_t from, const Life &life, uint64_t now, bool last_window_once, const Graph &graph, const Link &link, bool &settles)
{
	std::optional<std::vector<char>> whole;
	bool began = false;
	const auto was = o.in.asked.find(p.name);
	const Class of = was != o.in.asked.end() ? was->second.of : Class::step;
	if (!o.in.take(p, from, life, now, whole, last_window_once, link.jitter_ns, began))
		return false;
	if (began)
		for (auto &[n, before] : o.in.asked)
			if (before.to == from && before.kept.at != 0 && before.of == of && graph.made_before(n, p.name))
				o.in.lost_by(before, now + link.jitter_ns, true, from);
	const auto a = o.in.asked.find(p.name);
	// (... or what is missing of one is lost by now, by what came after it: Fetch::lost_by)
	settles = settles || whole || (a != o.in.asked.end() && a->second.at() == 0) || o.in.lost_due(now);
	o.piece_came(p);
	if (whole)
		o.put(p.name, std::move(*whole));
	return true;
}

// Each value it lacks and has not asked for lately, of one node (Sources::whom). Taken: of a node that holds it, each
// time, as long as that one goes on giving it: what it gives lost is given again. With none known it is looked for: each
// time the candidate after the one it was asked of by name last (the turn is the value's, whatever else its candidates are
// asked meanwhile: Sources::by_name), which gives it if it holds it. Where asks are kept (Giving::kept) the ask goes first
// to a node that is to make the value and answers once it has it; the looking goes on all the same, for the value holding
// the node up: by name, on in the same turn, of nodes that may hold it by now, which give it if they do and keep nothing of
// the ask if they do not (look_on); as fast if the node the ask is left with is behind others of its stage, a candidate a
// poll period if it is not. So a node that holds the value is asked within a bound whatever is expected of the others, and
// one found is asked from then on. What comes in pieces is kept only of a value still asked.
//
// The candidates are asked in a turn. One asked by name is asked so no more in it, and that is all: it said of the value
// what was so then, and once it says that it holds it, or is to make it, it is asked as any that does, wherever the turn
// is. A node the turn is through with is asked no more in it whatever its record says (Asked::passed): one that said it
// holds the value not though it was taken to; one that holds it and gave nothing from one answer to the next, nor came
// nearer to it (Fetch::answered). So none is settled on whatever it says, and none is judged: it is asked in the next
// turn as any other. Once none is left by name the turn is over, and the next begins once an ask's time has gone by
// since a node was last asked. That a turn went by with the value given by none says nothing, and nothing goes by it:
// the value is asked for as long as it is lacked.
//
// Asked once (Settings::asked_once): an ask that waits at a node that is to make the value is state that node keeps,
// and said again it tells the node what it was told: who wants what follows from the asker's step, which moves once a
// step, not each time an answer takes. So the asker speaks while it does not know the node keeps the ask, and when the
// ask says something new. It knows by that node's word (Answer::kept): that it heard the ask says nothing of whether it
// had room for it. And it goes by that word as long as the word can be so still: while the node is in the life it said
// it in and, by its record, is to make the value (one that made it gave it, and keeps the ask no more: what was lost of
// it is asked for as of any that holds it); and for a poll period, after which it is said again (an ask is kept a few
// of them, and a node gone is found); each time once the value is late (expect_made_with), or is wanted for more than
// it was asked for as. Another node chosen, or the same in another life, it is said to that one. An ask of a node that
// holds the value, a fact, is said each time; so is one for a value of which a piece came. What a node makes when
// asked, and what is wanted to make that, wait so too: the node keeps the ask as it keeps any, and gives what it made.
//
// A name is looked at when it is to be asked (Fetch::due), not each time: between, its ask stands as it was left. And
// an ask that waits so for a value that holds nothing up yet is not looked at until it is to be said again: of whom it
// is asked is found once for each time it is said, not once an answer's time (Fetch::stands). That a node keeps an ask
// is so as it last said: what is heard of it other than it was, the asks that stand at it are looked at now
void Asking::ask(Owner &owner, const std::vector<int32_t> &heard)
{
	Fetch &f = owner.in;
	for (int32_t x : heard)
		f.heard(x);
	const Reading rd = owner.reading();
	const uint64_t now = src.now;
	const Timing &times = src.times;
	const Terms &terms = src.terms;
	const Switches &switches = src.switches;
	const Graph &graph = src.graph;
	const Peers &peers = src.peers;
	// (asked again as long after of whichever node: a link's condition is its profile's, Evidence::link)
	const uint64_t again = times.ask_again(terms.link);
	const std::vector<Asked *> due = f.due(now, again);
	if (src.verify) {
		// as each time it would find them, looking at every name wanted
		std::vector<Asked *> all;
		std::set<Name> names;
		bool listed = true;
		size_t stand = 0;
		for (uint32_t g = 0; g < f.groups.size(); g++)
			for (uint32_t i = 0; i < f.groups[g].size(); i++) {
				if (!f.groups[g][i] || !names.insert(f.groups[g][i]->name).second)
					continue;
				const auto a = f.asked.find(f.groups[g][i]->name);
				listed = listed && a != f.asked.end() && a->second.place() == Asked::Place{ g, i };
				if (listed && a->second.until() == 0 && (a->second.at() == 0 || now - a->second.at() >= again))
					all.push_back(&a->second);
				stand += listed && a->second.until() != 0;	// (after now: one whose time came is to be asked now)
				listed = listed && (a->second.until() == 0 || a->second.until() > now);
			}
		if (!listed || names.size() != f.asked.size() || all != due || stand != f.stand_now()) {
			src.net.log(std::format("node {}: what it kept of what it asks for is other than what it wants", src.id));
			std::abort();
		}
	}
	auto datagram_to = [&](int32_t x) -> Datagram & { return datagram(x); };
	const uint32_t place = due.empty() ? 0 : src.place();
	for (Asked *due_now : due) {
		Asked &a = *due_now;
		const Want &w = f.want(a);
		bool lost_all = false;
		int32_t lost_of = -1;
		const bool evident = f.lost_now(a, now, lost_all, lost_of);	// by what came, what is missing of it was lost (Fetch::lost_by)
		if (a.lacked_since == 0)
			a.lacked_since = now;
		// The node asked last that is passed: it gives nothing (Asked::still). One that was only the next by name is not:
		// the turn is past it
		if (a.still)
			Fetch::pass(a, a.word.of);
		// its counterpart, which the ask was left with on no word of it (Sources::to_make), has not answered since
		if (a.left && a.to == a.own && !peers.ev.answering_entry(a.to, now) && !peers.ev.quiet(a.to, now))
			a.own_silent = true;
		a.still = false;
		// (what is asked several at once of the same nodes, a value of each step to fill a log or each range of one whole, is
		// asked each of another of those that hold it, so that they come over as many links up)
		const uint32_t turn = turn_of(w, place);
		Whom d = src.whom(w, a, rd, turn, owner.far());
		if (d.over) {	// the turn is over
			a.passed.clear();
			a.named = {};
			a.own_silent = false;
			d = now - a.last >= again ? src.whom(w, a, rd, turn, owner.far()) : Whom{};
		}
		if (d.over)
			a.named = {};
		else if (d.named)
			a.named = *d.named;
		// The value waits on a forecast: what makes it for this node is there and makes it soon, its counterpart
		// (own_makes_soon) or this node of parts to come (lazy). A node that holds it is seen: a fact, that the value
		// is made elsewhere, and it stays one whether that node answers on or not. It is not asked at once. A stage's
		// nodes are past a step a moment apart, and the first of them holds what the stage hands on and the sum alone
		// for that moment: asked then by every node that takes them, its link up carries the others' share and its
		// own next part waits behind. So the wait is late a poll period after the fact was first seen (late_at, kept
		// with the ask as long as the wait lasts; as it is late once a value made with it came), and what the wait
		// costs when its forecast fails is no more than that
		const bool made_here = w.lazy && f.parts_come(a);
		if (d.taken && (made_here || (d.x != a.own && a.from < 0 && src.own_makes_soon(w, a, rd)))) {
			if (a.late_at == 0)
				a.late_at = now + times.poll;
			if (now < a.late_at)
				d = made_here ? Whom{} : Whom{ a.own, false, Maker::soon };
		}
		if (made_here && !d.taken) {	// it waits here: no one to ask
			f.asked_at(a, now);
			continue;
		}
		const int32_t own = a.own, x = d.x;
		const bool taken = d.taken;	// of a node that gives it
		const bool with_maker = d.maker != Maker::no;	// its ask is left with a node that is to make it
		f.asked_at(a, now);	// asked; or no one to ask now: looked at again a while after
		if (!with_maker || x != a.to)
			a.kept = {};	// it waits at that node no more
		if (x != a.to)
			a.word = {};	// (what the node asked now said before it was gone from is of a queue that is no more)
		// a range of a shard or of tables: they come of as many nodes at once as answer and hold them
		// (WeightsExchange::say_wants), so each that may is asked about itself when it is time, and is known an answer's
		// time after, not once it happens to speak to this one
		if (in_storage(w.name))
			for (int32_t o : src.near(w, turn))
				if (o != x && !peers.ev.answering_entry(o, now) && peers.ev.ask_due(o, now))
					datagram_to(o);
		if (x < 0)
			continue;
		a.taken = taken;
		a.left = with_maker;
		a.maker = d.maker;
		a.last = now;
		// its counterpart, while another is asked (it did not answer) and it says nothing: asked about
		// itself when it is time, so that once it is heard again the next value is asked of it
		if (own >= 0 && own != x && peers.ev.ask_due(own, now) && !peers.ev.answering_entry(own, now))
			datagram_to(own);
		// The value not taken of a holder, and holding the node up (Want::holds_up: one asked ahead of its step holds
		// nothing up; from when is its computation's, not the ask's, which may be listed anew): it is looked for by
		// name, of who holds it now (Ask::ready: given if held, else nothing kept of the ask nor made for it). Of its
		// counterpart and the nodes of its own shard, which take what it takes and are the likeliest to hold it, each
		// poll period. Of its other candidates one after another, on in the value's turn by name (Sources::by_name), one
		// a poll period from a poll period on: where the node the ask is left with is as far as any of its stage, no one
		// has the value yet, and each other that is to make it does so a moment before or after that one. Asked just
		// then it would give all of it besides, and its link up is taken from who it is to give it to.
		//
		// But if that node is behind, or nothing fresh is heard of it, the value is likely with others already, whose
		// records do not say so: it is looked for at once (with no word of it, from when its answer would have come), and
		// of one an answer's time after another, as the ask itself goes from one to the next when it is left with none, so
		// that who holds it is found as soon as when no ask is kept. Behind: by its record it is more than a step before
		// the farthest that a node of its stage has made, as far as is known here (Owner::made_to; one step before, its
		// word may be older than the other's)
		const LaneRecord *maker = with_maker ? rd.made_by(peers.ev, x, now) : nullptr;
		const bool behind = with_maker && (!maker || works_from(*maker) + 1 < owner.made_to(graph.made_on(w.name).stage));
		auto look_on = [&](uint32_t off, uint32_t len) {
			if (taken || w.holds_up == HoldsUp::not_yet)
				return;
			const uint64_t since = w.holds_up == HoldsUp::stopped ? std::max(a.lacked_since, owner.stopped_at()) : a.lacked_since;
			if (now - since < (!behind ? times.poll : maker ? 0 : again))
				return;
			const auto due = [&](uint64_t looked_at, uint64_t each) { return looked_at < since || now - looked_at >= each; };
			auto look = [&](int32_t o) { datagram_to(o).asks.push_back(Ask{ w.name, off, len, true, w.of }); };
			const int32_t shard = src.here.shard;
			if (due(a.shard_looked_at, times.poll)) {
				a.shard_looked_at = now;
				const Candidates of = src.of(w);
				const auto may = [&](int32_t o) { return o != x && src.candidate(o) && of.place(o) && (!peers.ev.quiet(o, now) || peers.ev.ask_due(o, now)); };
				if (may(own))
					look(own);
				if (shard >= 0)
					for (int32_t o : graph.nodes_on(shard))
						if (o != own && may(o))
							look(o);
			}
			if (due(a.next_looked_at, behind ? again : times.poll)) {
				a.next_looked_at = now;
				for (int k = 0; k < 3; k++) {	// (past its counterpart, looked at above, and round by the first)
					const Whom next = src.by_name(w, a, turn, x, shard);
					a.named = next.over ? Candidates::Turn{} : *next.named;
					if (next.x >= 0 && next.x != own) {
						look(next.x);
						break;
					}
				}
			}
		};
		const Name &name = w.name;
		const auto slot = f.coming.find(name);
		// What is missing of it was lost on its way, by what came since (evident): it is asked for as that, of the node
		// it was on its way from, however its ask was left; of a parity's run alone, if that parity is kept still
		const bool lost_run = evident && x == lost_of && !lost_all && slot != f.coming.end() && slot->second.parity;
		const bool lost = evident && x == lost_of && lost_all;
		// it waits at x to be made (no piece of it came: one that came says the value is there, and what is missing of it is
		// asked for, by its pieces, once none came for a while: Fetch::take), x keeps it, by its word of no longer than a
		// poll period ago; and it has nothing new to say
		if (switches.asked_once && a.kept.at != 0 && a.kept.life == peers.ev.life_heard(x) && a.kept.at + times.poll > now && a.of == w.of &&
		    slot == f.coming.end() && !(a.late_at != 0 && now >= a.late_at) && !lost) {
			look_on(0, times.window(peers.ev.link(x)));
			if (w.holds_up == HoldsUp::not_yet)	// (nothing waits for it: looked at again as it is to be said again, or is late)
				f.stands(a, a.late_at != 0 ? std::min(a.kept.at + times.poll, a.late_at) : a.kept.at + times.poll);
			continue;
		}
		if (a.kept.at != 0 && (a.of != w.of || slot != f.coming.end() || lost))	// (x keeps its ask: said now, it says something new)
			said_anew.insert(x);
		f.asks(a, x, w.of);
		// the window from the first piece missing; of it, the pieces missing only (those that came after a lost one stay)
		const uint32_t window = times.window(peers.ev.link(x));
		uint32_t off = 0;
		std::vector<Ask> gaps;
		if (slot != f.coming.end())
			for (const auto &[at, len] : slot->second.gaps(window, off))
				gaps.push_back(Ask{ name, at, len, false, w.of, lost });
		if (gaps.empty())
			gaps.push_back(Ask{ name, off, window, false, w.of, lost });
		a.off = off;
		a.len = window;
		// lost of it, the pieces missing of the run of the parity kept alone: those, and nothing else of it now (the rest
		// may be on its way: asked for once none came for a while)
		if (lost_run) {
			gaps.clear();
			for (const auto &[at, len] : slot->second.parity_gaps())
				gaps.push_back(Ask{ name, at, len, false, w.of, true });
		}
		for (const Ask &g : gaps)
			datagram_to(x).asks.push_back(g);
		// said again as its poll period at x is over: so are the others that wait there, and their periods begin again with
		// its own, so that all go in one datagram from then on, and their answers in one. (Its own does as x answers: until
		// then it is said again each time, and they with it.) In place of them all one word may go, that they are as
		// before (as_before)
		if (a.kept.at != 0 && a.kept.at + times.poll <= now) {
			for (auto &[other, o] : f.asked)
				if (&o != &a && o.to == x && o.kept.at != 0 && !f.coming.count(other)) {
					datagram_to(x).asks.push_back(Ask{ other, o.off, o.len, false, o.of });
					o.kept.at = now;
				}
			said_again.insert(x);
		}
		look_on(off, window);
	}
}

// the datagram of this settling's that asks x (its header first), begun if there is none; one
// full is sent, and another begun
Datagram &Asking::datagram(int32_t x)
{
	auto [it, first] = out.try_emplace(x);
	if (first || header_size(it->second) + ask_bytes > datagram_bytes) {
		if (!first)
			sender.send(x, std::move(it->second));
		it->second = sender.head(x, header_most);
		it->second.asking = true;
	}
	return it->second;
}

// The asks left with x that x said it keeps were said again in this settling, their poll period over (ask). In place of
// each of them in the datagram x is told that they are as before (AsBefore): how many, and the digest of their names,
// of all that any owner here left with x and x said it keeps. x answers whether that is what it keeps for this node,
// and keeps them on if it is (Node::answer). Only if x said of each of them in this life of its that it keeps it, and
// none says anything new of itself. And not if they were said so last and x has not answered since that it is the
// same (as_before_waits): what x keeps may be other than is thought here, so they go one by one, as they are in the
// datagram, and x says of each whether it keeps it
void Asking::as_before(int32_t x)
{
	if (as_before_waits.erase(x) > 0 || said_anew.count(x) > 0 || !src.switches.asked_once)
		return;
	const auto d = out.find(x);
	if (d == out.end())
		return;
	const Life life = src.peers.ev.life_heard(x);
	std::set<Name> names;
	for (const Fetch *f : src.asks)
		for (const auto &[n, a] : f->asked)
			if (a.to == x && a.kept.at != 0) {
				if (!(a.kept.life == life) || f->coming.count(n) > 0)
					return;
				names.insert(n);
			}
	AsBefore all{ (uint16_t)names.size(), 0 };
	for (const Name &n : names)
		all.digest ^= name_digest(n);
	std::erase_if(d->second.asks, [&](const Ask &q) { return !q.ready && !q.lost && names.count(q.name) > 0; });
	d->second.as_before = all;
	as_before_waits[x] = all.digest;
}

void Asking::send()
{
	for (int32_t x : said_again)
		as_before(x);
	for (auto &[x, d] : out)
		sender.send(x, std::move(d));
}

}	// namespace protocol
