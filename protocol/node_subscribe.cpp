// Asks kept (Switches::asks_kept): a value is asked of the node that is to make it before any node has it, and that node
// keeps the ask and gives the value the moment it has it. In a pipeline that flows the node that takes a value waits for
// the one that makes it, so most values are asked before they are: kept, an ask costs the value one trip from the moment
// it is made; not kept, the asker finds it at its next turn through the candidates.
//
// That a node will make a value is a forecast: its record says where it stands, not that what it waits for will come.
// So it decides nothing but where an ask waits. A node that holds the value is asked before any that is to make it
// (Node::giver sees none of this file), and while an ask waits here the asker goes on looking for a holder, a candidate
// a poll period (Node::ask_for). Without asks kept every ask is of a node that may hold the value now, each candidate in
// its turn, and a request is as right and only slower.
#include <algorithm>
#include <cstdlib>
#include <format>

#include "protocol/node.h"

namespace protocol {

// ---- the asker

// node x makes a value, by its record (Graph::makes; soon: Graph::makes_soon)
// (one not told of the lane's admission yet works from the attempt's start: the ask tells it)
bool Node::makes(int32_t x, const Entry &e, const Name &n, const Lane *l, bool soon) const
{
	if (!layout.is_node(x))
		return false;
	Name m = n;
	if (m.kind == Kind::snapshot)
		m.by = x;
	const int K = l ? l->terms.retention_steps : terms.request.retention_steps;
	auto by = [&](const LaneRecord &r, const Told &told) { return soon ? graph.makes_soon(x, e.self, r, told, K, m) : graph.makes(x, e.self, r, told, K, m); };
	if (!l || n.kind == Kind::rows)	// of no request, or made by the layout alone
		return by(at_start, Told{});
	const LaneRecord *r = fresh_record(x, *l);
	return r && by(*r, l->told);
}

// what node x is to a value it does not hold, by its record: to make it soon (2), or later (1); neither (0)
int Node::maker(int32_t x, const Entry &e, const Name &n, const Lane *l) const
{
	return holds(x, e, n, l) ? 0 : makes(x, e, n, l, true) ? 2 : makes(x, e, n, l) ? 1 : 0;
}

// The node an ask for a value no node is known to hold is left with: one that is to make it soon before one that is to
// later (Graph::makes_soon); the asker's counterpart by the layout (own) that has said nothing of the lane is by the
// layout about to make it, until it says otherwise or is found quiet, so that a request's first value is asked of it and
// which other nodes the asker happens to have heard does not take it from the node the layout gives it. Of several
// alike as Evidence::classified has it. -1: none, or asks are not kept.
//
// since: when the asker began to lack the value. A node asked once (Settings::asked_once) is heard once a poll period,
// and the step wanted moves on meanwhile: what it said before the value was wanted says less than it has done, never
// more. So the asker's counterpart is taken as to make the value soon until what it said since says later: a record
// puts the layout's node behind another only if it is no older than the want
int32_t Node::maker_to_ask(const Want &w, const std::vector<int32_t> &xs, int32_t last, const Lane *l, int32_t own, uint64_t since) const
{
	if (!switches.asks_kept)
		return -1;
	return peers.ev.classified(xs, l ? l->k : -1, now,
			     [&](int32_t x, const Entry &e) {
				     int k = maker(x, e, w.name, l);
				     if (k == 1 && x == own && l && switches.asked_once)
					     if (const Heard *h = peers.ev.fresh_said(x, e, l->k, now); !h || h->echo < since)
						     k = 2;
				     return std::pair<int, int32_t>{ k, 0 };
			     },
			     last, place(), own, 2)
		.node;
}

// a node that answers is to make n, by its record: its ask can wait there (soon: is to make it soon)
bool Node::maker_known(const Lane &l, const Name &n, bool soon) const
{
	if (!switches.asks_kept)
		return false;
	for (int32_t x : graph.candidates(n))
		if (const Entry *e = x == id ? nullptr : peers.ev.answering_entry(x, now); e && maker(x, *e, n, &l) > (soon ? 1 : 0))
			return true;
	return false;
}

// The asker's counterpart by the layout is there and is to make the value soon, by what it said (as maker_to_ask takes
// it: what it said before the value was wanted says less than it has done). While it is, its forecast is gone by though
// another node holds the value: for a poll period from when one was first seen to (ask_for)
bool Node::own_makes_soon(const Want &w, const Asked &a, const Lane *l) const
{
	if (!switches.asks_kept || a.own < 0 || !l)
		return false;
	const Entry *e = peers.ev.answering_on(a.own, l->k, now);
	if (!e)
		return false;
	int k = maker(a.own, *e, w.name, l);
	if (k == 1 && switches.asked_once)
		if (const Heard *h = peers.ev.fresh_said(a.own, *e, l->k, now); !h || h->echo < a.lacked_since)
			k = 2;
	return k == 2;
}

// ---- the asked

// it is to have a value it lacks: it makes or reads it for who asks, or makes it as it goes on (by its own record)
bool Node::will_have(const Lane &l, const Name &n) const
{
	return makes_on_demand(l, n) || graph.makes(id, self_, l.rec, l.told, l.terms.retention_steps, n);
}

// an ask for what it lacks is kept: of a lane's request, if it is to have it (will_have); of a shard's weights, while
// the range is read
void Node::keep_ask(Give &g, const Lane *l, const Name &n, int32_t from, const Awaited &w)
{
	if (switches.asks_kept && (!l || will_have(*l, n)))
		g.keep(n, from, w);
}

// The asks it kept: each answered once it holds what was asked (its KV cache as it is: the snapshot it packed, by that
// one's name), or dropped three poll periods after it was last said (Timing::asks_kept_for), or once it makes the value no more. That last the asker is told at
// once, by what the node says of itself: the forecast it left the ask on is over (a node takes an all-reduce's sum of
// another and makes its own part no more), and the asker, which else looks for a holder a candidate a poll period,
// asks at once for what the record says the node holds instead.
//
// An ask kept stands as it was left until what it reads is other: so each time only those are looked at whose value
// came to be held (the names of held_changed; a slice's, the whole it is cut of), and the one for its KV cache as it
// is; and all of them when what it will have may be other (Give::WillHave), when the request or a token came (held by
// the request and the step alone: Node::held), or when the earliest may have waited as long as an ask is kept (Give::kept_since)
void Node::give_awaited(Give &g, const std::vector<Name> &held_changed, const Lane *l)
{
	Values &values = l ? lanes_[(size_t)l->k].run->values : weights_read;
	std::set<int32_t> no_more;	// the askers of asks dropped as what it makes no more
	// the asks for a name: given, dropped, or left; dry: only whether any would be given or dropped
	auto look = [&](std::map<Name, std::map<int32_t, Awaited>>::iterator it, bool dry) {
		const Name *as = &it->first;
		Values::Bytes b;
		bool keep = true;
		if (l) {
			b = to_give(*l, it->first);
			if (!b && it->first.kind == Kind::snapshot && it->first.round == packed_round) {
				keep = gives_kv_cache(*l);
				if (const auto *p = keep ? packed_to_give(*l) : nullptr) {
					as = &p->first;
					b = p->second.shared;
					if (!dry)
						values.asked(p->first, now);
				}
			} else if (!b)
				keep = will_have(*l, it->first);
		} else
			b = values.share(it->first);
		bool any = false;
		for (auto a = it->second.begin(); a != it->second.end();)
				up.give(a->first, Ask{ *as, a->second.off, a->second.len }, *b, a->second.echo, now, ev.link(a->first));
			if (b || !keep || now - a->second.at > times.asks_kept_for()) {
				any = true;
				if (dry)
					break;
				if (b)
					up.give(a->first, Ask{ *as, a->second.off, a->second.len }, b, a->second.echo, now, ev.link(a->first), precedence(a->first, l));
					up.give(a->first, Ask{ *as, a->second.off, a->second.len }, b, a->second.echo, now, peers.ev.link(a->first));
				else if (!keep)
					no_more.insert(a->first);
				a = it->second.erase(a);
			} else
				++a;
		return any;
	};
	// who waited for what it makes no more is told so, by what it says of itself: its record says what it holds instead
	auto say_no_more = [&] {
		for (int32_t x : no_more)
			send(x, head_to(x, l ? l->k : -1, datagram_bytes));
	};
	std::optional<Give::WillHave> will;
	if (l)
		will = Give::WillHave{ self_.shard, self_.loaded, self_.role, l->run->req.has_value(), l->rec, l->told, l->run->cps.changes(), peers.placed };
	bool all = g.will_have != will || Give::gone_by(g.kept_since, now, times.asks_kept_for()) ||
		   std::any_of(held_changed.begin(), held_changed.end(), [](const Name &n) { return n.kind == Kind::request || n.kind == Kind::token; });
	if (all) {
		g.will_have = will;
		g.kept_since = Give::none;
		for (auto it = g.awaited.begin(); it != g.awaited.end();) {
			look(it, false);
			for (const auto &[from, a] : it->second)
				g.kept_since = std::min(g.kept_since, a.at);
			it = it->second.empty() ? g.awaited.erase(it) : std::next(it);
		}
		say_no_more();
		return;
	}
	if (g.awaited.empty())
		return;
	std::set<Name> names;	// in the order of the names, as all of them are looked at
	for (const Name &n : held_changed) {
		names.insert(n);
		if (n.slice < 0 && (n.kind == Kind::part || n.kind == Kind::sum))
			for (int k = 0; k < layout.P; k++)
				names.insert(slice_name(n, k));
	}
	if (l)
		names.insert(packed_name(l->told.request(), res.shard, NONE, id));
	for (const Name &n : names)
		if (auto it = g.awaited.find(n); it != g.awaited.end()) {
			look(it, false);
			if (it->second.empty())
				g.awaited.erase(it);
		}
	say_no_more();
	if (verify)
		for (auto it = g.awaited.begin(); it != g.awaited.end(); ++it)
			if (look(it, true)) {
				net.log(std::format("node {}: lane {}: an ask it kept for {} was to be looked at", id, l ? l->k : -1, it->first.str()));
				std::abort();
			}
}

}	// namespace protocol
