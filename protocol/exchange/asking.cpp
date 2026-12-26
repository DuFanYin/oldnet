// One settling's asks, and the pieces that come of them.
#include "protocol/exchange/asking.h"

#include <algorithm>
#include <cstdlib>
#include <format>
#include <optional>

namespace protocol {

bool take_piece(Owner &o, const Piece &p, int32_t from, const Life &life, uint64_t now, bool last_window_once, bool &settles)
{
	std::optional<std::vector<char>> whole;
	if (!o.in.take(p, from, life, now, whole, last_window_once))
		return false;
	const auto a = o.in.asked.find(p.name);
	settles = settles || whole || (a != o.in.asked.end() && a->second.at() == 0);
	o.piece_came(p);
	if (whole)
		o.put(p.name, std::move(*whole));
	return true;
}

// Each value it lacks and has not asked for lately, of one node. Taken: of a node that gives it (giver), each time, what
// it gives lost. With none known it is looked for: each time the candidate after the one it was asked of last
// (Evidence::next_in_turn: the turn is the value's, whatever else its candidates are asked meanwhile), which gives it if
// it holds it; one that answered it has not is asked again at the value's next turn through them, the value made
// meanwhile or not. Where asks are kept (Giving::kept) the ask goes first to a node that is to make the value and
// answers once it has it; the looking goes on all the same, slower: the value holding the node up for a poll period, each
// period it is looked for by name of nodes that may hold it by now, which give it if they do and keep nothing of the
// ask if they do not (look_on). So a node that holds the value is asked within a bound whatever is expected of the others,
// and one found is asked from then on. What comes in pieces is kept only of a value still asked.
//
// Asked once (Settings::asked_once): an ask that waits at a node that is to make the value is state that node keeps,
// and said again it tells the node what it was told: who wants what follows from the asker's step, which moves once a
// step, not each time an answer takes. So the asker speaks while it does not know the node has the ask, and when the
// ask says something new. Said, the ask is heard once the node echoes the very datagram that named every ask waiting
// at it (Evidence::told_asks; the echo of a later datagram, a piece given to that node, would hide a loss); until then
// it is said each time, as without the setting. Heard, it is said again: with whatever is said to that node (ask); once
// the node has heard none for a poll period (the ask kept lives a timeout, and a node gone is found); each time once
// the value is late (expect_made_with) or is wanted now, made when asked for, or wanted to make what another asked for.
// Another node chosen, it is said to that one. An ask of a node that holds the value, a fact, is said each time; so is
// one for a value of which a piece came
//
// A name is looked at when it is to be asked (Fetch::due), not each time: between, its ask stands as it was left
void Asking::ask(Owner &owner, const std::vector<Want> &ws, bool same)
{
	Fetch &f = owner.in;
	const Reading rd = owner.reading();
	const int lane = rd.lane;
	const uint64_t now = src.now;
	const Timing &times = src.times;
	const Terms &terms = src.terms;
	const Switches &switches = src.switches;
	const Graph &graph = src.graph;
	const Peers &peers = src.peers;
	if (!same || f.relist) {
		std::vector<Name> names;
		for (const Want &w : ws)
			names.push_back(w.name);
		f.list(std::move(names));
	}
	asking.push_back({ &f, lane });
	// (asked again as long after of whichever node: a link's condition is its profile's, Evidence::link)
	const uint64_t again = times.ask_again(terms.link);
	const std::vector<Asked *> due = f.due(now, again);
	if (src.verify) {
		// as each time it would find them, looking at every name wanted
		std::vector<Asked *> all;
		bool listed = ws.size() == f.listed.size() && ws.size() == f.asked.size();
		for (size_t i = 0; listed && i < ws.size(); i++) {
			const auto a = f.asked.find(ws[i].name);
			listed = ws[i].name == f.listed[i] && a != f.asked.end() && a->second.place() == i;
			if (listed && (a->second.at() == 0 || now - a->second.at() >= again))
				all.push_back(&a->second);
		}
		if (!listed || all != due) {
			src.net.log(std::format("node {}: lane {}: what it kept of what it asks for is other than what it wants", src.id, lane));
			std::abort();
		}
	}
	auto datagram_to = [&](int32_t x) -> Datagram & { return datagram(x, lane); };
	const uint32_t turn = due.empty() ? 0 : src.place();
	for (Asked *due_now : due) {
		Asked &a = *due_now;
		const Want &w = ws[a.place()];
		if (a.lacked_since == 0)
			f.begins_lacking(a, w.name, now, sender.stamp());
		// (a value wanted to fill a log: each step's of another of the nodes that hold it, in turn from the asker's own
		// place, so that the steps asked at once come over as many links up)
		Whom d = src.whom(w, a, rd, w.peer ? turn + (uint32_t)w.name.step : turn, owner.asked_serial);
		// The value waits on a forecast: what makes it for this node is there and makes it soon, its counterpart
		// (own_makes_soon) or this node of parts to come (lazy). A node that holds it is seen: a fact, that the value
		// is made elsewhere, and it stays one whether that node answers on or not. It is not asked at once. A stage's
		// nodes are past a step a moment apart, and the first of them holds what the stage hands on and the sum alone
		// for that moment: asked then by every node that takes them, its link up carries the others' share and its
		// own next part waits behind. So the wait is late a poll period after the fact was first seen (late_at, kept
		// with the ask as long as the wait lasts; as it is late once a value made with it came), and what the wait
		// costs when its forecast fails is no more than that
		if (d.taken && (w.lazy || (d.x != a.own && a.from < 0 && src.own_makes_soon(w, a, rd)))) {
			if (a.late_at == 0)
				a.late_at = now + times.poll;
			if (now < a.late_at)
				d = w.lazy ? Whom{} : Whom{ a.own, false, true };
		}
		if (w.lazy && !d.taken) {	// it waits here: no one to ask
			f.asked_at(a, now);
			continue;
		}
		const int32_t own = a.own, x = d.x;
		const std::vector<int32_t> &xs = a.xs;
		const bool taken = d.taken;	// of a node that gives it
		const bool with_maker = d.with_maker;	// its ask is left with a node that is to make it
		f.asked_at(a, now);	// asked; or no one to ask now: looked at again a while after
		if (!with_maker || x != a.to)
			a.said = 0;	// it waits at that node no more
		if (x < 0)
			continue;
		// its counterpart, while another is asked (it did not answer) and it says nothing of the lane: asked about
		// itself when it is time, so that once it is heard again the next value is asked of it
		if (own >= 0 && own != x && peers.ev.ask_due(own, now) && !(peers.ev.answering_entry(own, now) && (rd.lane < 0 || peers.ev.fresh_said(own, rd.lane, now))))
			datagram_to(own);
		// The value not taken of a holder, and holding the node up for a poll period (Want::holds_up: one asked ahead
		// of its step holds nothing up, and the nodes that take it too hold it a moment before it comes here; the
		// time is its computation's, not the ask's, which may be listed anew): it is looked for by name, of who holds it now
		// (Ask::ready: given if held, else nothing kept of the ask nor made for it). Each period of its counterpart and
		// the nodes of its own shard, which take what it takes and are the likeliest to hold it, and of one more of its
		// other candidates, in the value's turn. So a node that holds the value and whose record does not say so is
		// found, as it is by the search when no ask is kept
		auto look_on = [&](uint32_t off, uint32_t len) {
			if (taken || w.holds_up == HoldsUp::not_yet)
				return;
			const uint64_t since = w.holds_up == HoldsUp::stopped ? std::max(a.lacked_since, owner.stopped_at()) : a.lacked_since;
			if (now - std::max(since, a.probed_at) < times.poll)
				return;
			a.probed_at = now;
			auto look = [&](int32_t o) { datagram_to(o).asks.push_back(Ask{ w.name, off, len, true }); };
			std::vector<int32_t> rest;
			for (int32_t o : xs)
				if (o == x)
					continue;
				else if (o != own && !graph.listed_on(o, src.here.shard))
					rest.push_back(o);
				else if (!peers.ev.quiet(o, now) || peers.ev.ask_due(o, now))
					look(o);
			if (const int32_t o = peers.ev.next_in_turn(rest, now, turn, a.looked, -1); o >= 0) {
				a.looked = o;
				look(o);
			}
		};
		const Name &name = w.name;
		const auto slot = f.coming.find(name);
		// it waits at x to be made (no piece of it came: one that came says the value is there, and what is missing of it is
		// asked for, by its pieces, once none came for a while: Fetch::take), x has heard it, and none for no longer than a
		// poll period; and it has nothing new to say
		const uint64_t heard = a.said != 0 ? peers.ev.asks_heard(x) : 0;
		if (a.said != 0 && slot == f.coming.end() && heard >= a.said && heard + times.poll > now && !(a.late_at != 0 && now >= a.late_at) &&
		    w.hint < 0 && !graph.made_when_asked(name)) {
			look_on(0, times.window(peers.ev.link(x)));	// (it goes with what else waits at x, should an ask be said to x this time: waiting)
			continue;
		}
		// the window from the first piece missing; of it, the pieces missing only (those that came after a lost one stay)
		const uint32_t window = times.window(peers.ev.link(x));
		uint32_t off = 0;
		std::vector<Ask> gaps;
		if (slot != f.coming.end())
			for (const auto &[at, len] : slot->second.gaps(window, off))
				gaps.push_back(Ask{ name, at, len });
		if (gaps.empty())
			gaps.push_back(Ask{ name, off, window });
		a.to = x;
		a.off = off;
		a.len = window;
		windows.insert(&a);
		if (with_maker && switches.asked_once && slot == f.coming.end())
			said.emplace_back(x, &a);
		for (const Ask &g : gaps)
			datagram_to(x).asks.push_back(g);
		look_on(off, window);
	}
}

// Asked once: what else waits at a maker an ask is said to goes with it. That datagram names every ask waiting at the
// node: once the node echoes it, it has them all (Evidence::told_asks). What waits at a node is every ask left with it
// (said) but those said this time by their windows; they go in the order they were asked for
void Asking::waiting()
{
	std::set<int32_t> makers;
	for (const auto &[x, a] : said)
		makers.insert(x);
	if (makers.empty())
		return;
	struct Waiting {
		Name name;
		Asked *asked;
		Fetch *fetch;
		int lane;
	};
	std::map<int32_t, std::vector<Waiting>> waits;
	for (const Of &g : asking) {
		std::vector<Asked *> as;
		for (auto &[n, a] : g.fetch->asked)
			if (a.said != 0 && makers.count(a.to) && !windows.count(&a))
				as.push_back(&a);
		std::sort(as.begin(), as.end(), [](const Asked *a, const Asked *b) { return a->place() < b->place(); });
		for (Asked *a : as)
			waits[a->to].push_back({ g.fetch->listed[a->place()], a, g.fetch, g.lane });
	}
	for (const auto &[x, ws] : waits)
		for (const Waiting &w : ws) {
			datagram(x, w.lane).asks.push_back(Ask{ w.name, w.asked->off, w.asked->len });
			w.fetch->asked_at(*w.asked, src.now);
		}
}

// the datagram of this settling's that asks x (its header with the lane's section first), begun if there is none; one
// full is sent, and another begun
Datagram &Asking::datagram(int32_t x, int lane)
{
	auto [it, first] = out.try_emplace(x);
	if (first || header_size(it->second) + ask_bytes > datagram_bytes) {
		if (!first) {
			sender.send(x, std::move(it->second));
			split.insert(x);
		}
		it->second = sender.head(x, lane, header_most);
		it->second.asking = true;
	}
	return it->second;
}

// What was asked and not sent yet goes, each node's datagram with its stamp. An ask said to a node that is to make the
// value is heard once the node echoes that very datagram (Evidence::told_asks), unless the asks to it took more than
// one: none of them names all that waits there
void Asking::send()
{
	waiting();
	std::set<int32_t> makers;
	for (const auto &[x, a] : said)
		makers.insert(x);
	for (auto &[x, d] : out) {
		const uint64_t stamp = sender.send(x, std::move(d));
		if (!makers.count(x) || split.count(x))
			continue;
		ev.told_asks(x, stamp);
		for (const auto &[y, a] : said)
			if (y == x && a->said == 0)
				a->said = stamp;
	}
}

}	// namespace protocol
