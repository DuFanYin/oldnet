// Where a value comes from: by which names an owner's needs are asked, what a node's record says of a name, a name's
// candidates and whom of them it is asked of now.
#include "protocol/exchange/sources.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <format>
#include <map>
#include <optional>
#include <set>

namespace protocol {

// ---- what it lacks

// What it lacks of a lane's request, in the order it asks for it, need by need (needs), each name once: where it is first
// said, with what is said there of who may hold it
std::vector<Want> Sources::wants(const Owner &o) const
{
	std::vector<Want> out;
	std::set<Name> seen;
	const auto add = [&](const Want &w) {
		if (seen.insert(w.name).second)
			out.push_back(w);
	};
	for (const Need &g : o.needs(here))
		if (g.of == Need::Of::round) {
			const Reduce r = reduce(o, g.round);
			for (size_t i = 0; i < r.size(); i++)
				if (const std::optional<Want> w = want_at(r, i, g.holds_up))
					add(*w);
		} else
			for (const Want &w : routes(o, g))
				add(w);
	return out;
}

// the names a need is asked by, as things are: by which values are held and which are coming (reads_value says which names it
// looks at)
std::vector<Want> Sources::routes(const Owner &o, const Need &g) const
{
	using Of = Need::Of;
	std::vector<Want> out;
	const RequestId &request = o.reading().told->request();
	switch (g.of) {
	case Of::request: want(o, out, request_name(request), o.request_said()); break;
	case Of::jobs:
		for (const auto &[n, s] : o.out.jobs)	// likely of who asked
			if (!s.making)
				for (const Name &m : o.made_of(n))
					want(o, out, m, s.from);
		break;
	case Of::round: break;	// (reduce)
	case Of::value: want(o, out, g.name); break;
	case Of::log:
		if (!o.in_log(g.name)) {
			out.push_back(Want{ g.name });
			out.back().peer = true;
		}
		break;
	}
	for (Want &w : out) {
		w.holds_up = g.holds_up;
		w.of = g.of == Of::log ? Class::bulk : Class::step;
	}
	return out;
}

// a group looks at whether n is held, or coming: the request; the tokens and what the last stage hands on, of which
// its jobs are made; the parts and the sums of its all-reduce, and their slices; its one value
bool Sources::reads_value(const Need &g, const Name &n) const
{
	using Of = Need::Of;
	switch (g.of) {
	case Of::request: return n.kind == Kind::request;
	case Of::jobs: return n.kind == Kind::token || (n.kind == Kind::handed && n.at == graph.LAST());
	case Of::round:	// (the head's: the parts it gathers are of shards of other stages)
		if (n.step != g.step || n.round != g.round.round)
			return false;
		if (n.kind == Kind::sum)
			return n.at == g.round.stage;
		return n.kind == Kind::part && (layout.stage(n.at) == g.round.stage ||
						std::any_of(g.round.gathered.begin(), g.round.gathered.end(), [&](const Name &p) { return p.at == n.at; }));
	case Of::value:
	case Of::log: return n == g.name;
	}
	return true;
}

// Laid out anew if the lane's own state or the process's is other than it was laid out by, but that an all-reduce asked for
// already stays as it is kept; then each need brought up to what changed: an all-reduce by its values whose being held did
// (Reduce); any other made anew if a value it looks at is one whose being held changed, that began to come or comes no more.
// The same as wants gives, each time: with Settings::verify it is compared
void Sources::say_wants(Owner &o, Wanted &w, bool anew, const std::vector<Name> &held, const std::vector<Name> &coming) const
{
	std::vector<char> fresh;	// by need: its all-reduce is as things are now
	if (anew) {
		std::vector<Wanted::Routed> was = std::exchange(w.needs, {});
		size_t k = 0;	// (they keep their order: each looked for past the last found)
		for (Need &n : o.needs(here)) {
			Wanted::Routed &g = w.needs.emplace_back();
			g.need = std::move(n);
			if (g.need.of != Need::Of::round)
				continue;
			const auto one = std::find_if(was.begin() + (ptrdiff_t)k, was.end(), [&](const Wanted::Routed &x) { return x.reduce && x.need.round.sum == g.need.round.sum; });
			fresh.resize(w.needs.size());
			if (one == was.end()) {
				g.reduce = reduce(o, g.need.round);
				fresh.back() = true;
			} else {
				g.reduce = std::move(one->reduce);
				k = (size_t)(one - was.begin()) + 1;
			}
		}
	}
	fresh.resize(w.needs.size());
	Fetch &f = o.in;
	f.groups_are(w.needs.size());
	std::vector<size_t> places;
	for (size_t i = 0; i < w.needs.size(); i++) {
		Wanted::Routed &g = w.needs[i];
		const auto reads = [&](const Name &n) { return reads_value(g.need, n); };
		if (!g.reduce) {
			if (anew || std::any_of(held.begin(), held.end(), reads) || std::any_of(coming.begin(), coming.end(), reads))
				f.want(i, routes(o, g.need));
			continue;
		}
		Reduce &r = *g.reduce;
		places.clear();
		bool all = anew;
		if (!fresh[i])
			for (const Name &n : held)
				all |= reads(n) && held_other(o, g.need.round, r, n, places);
		const auto at = [&](size_t p) { f.want(i, p, want_at(r, p, g.need.holds_up)); };
		if (all) {
			f.places_are(i, r.size());
			for (size_t p = 0; p < r.size(); p++)
				at(p);
		} else
			for (size_t p : places)
				at(p);
	}
	f.said();
	if (verify && f.wants() != wants(o)) {
		net.log(std::format("node {}: what it kept of what it wants is other than what it wants", id));
		std::abort();
	}
}

// (what it makes itself when asked, it asks of no one: a step's rows of the tables its own storage holds)
void Sources::want(const Owner &o, std::vector<Want> &out, const Name &n, int32_t hint) const
{
	if (!o.holds(n) && !o.makes_on_demand(n))
		out.push_back(Want{ n, hint });
}

// All-reduces in slices (Terms::allreduce_slices, the group's): an all-reduce goes in slices where they end it sooner on a
// node's link up than the partial sums whole. Whole, a node gives its part to each of the stage's other shards (the
// handoff's: the next stage's) and adds theirs; in slices, a slice of it to each, and its slice of the sum, the own bytes
// first, to each other: a P-th of the bytes on each link. The same sum either way (protocol/base/reduce.h): without slices
// every all-reduce goes whole, and a step takes longer where the link up is what it waits for. Here, what a node asks for
// of such an all-reduce; what its step does with the slices is the run's (protocol/serving/run.cpp).

// An all-reduce it takes part in: the sum, or every other shard's part (in slices: of its shard's rank); at the head's its
// own part is its best and those of the shards it gathers, which are parts it takes too
Reduce Sources::reduce(const Owner &o, const Round &a) const
{
	Reduce r;
	r.over = o.holds(a.sum);
	if (r.over)
		return r;
	const int rank = o.sliced(a.stage, a.round, a.sum.step) ? layout.rank(here.shard) : -1;
	const auto value = [&](const Name &n) {
		Reduce::Value v;
		v.name = rank >= 0 ? slice_name(n, rank) : n;
		v.held = o.holds(v.name);
		return v;
	};
	r.sum = value(a.sum);
	for (const Name &p : a.gathered)
		r.parts.push_back(value(p));
	r.gathers = (uint32_t)r.parts.size();
	r.gathered = r.gathers > 0 && o.holds(part_name(a.sum.request, here.shard, a.round, a.sum.step));
	for (const Name &p : a.parts)
		if (p.at != here.shard)
			r.parts.push_back(value(p));
	for (uint32_t i = 0; i < r.parts.size(); i++)
		r.of_shard.emplace_back(r.parts[i].name.at, i);
	std::sort(r.of_shard.begin(), r.of_shard.end());
	for (const Name &p : rank >= 0 ? a.parts : std::vector<Name>{})
		if (const int k = layout.rank(p.at); k != rank) {
			Reduce::Value v;
			v.name = slice_name(a.sum, k);
			v.held = o.holds(v.name);
			r.slices.push_back(v);
		}
	return r;
}

// The being held of n, a value of this all-reduce (reads_value), changed: of the whole sum, of a slice of it (or of every one, cut
// of the whole), of a part. places: where, of its places, what is wanted may be other. Whether all of them are other: it
// is over, or no more
bool Sources::held_other(const Owner &o, const Round &a, Reduce &r, const Name &n, std::vector<size_t> &places) const
{
	const auto held = [&](Reduce::Value &v, size_t place) {
		if (std::exchange(v.held, o.holds(v.name)) != v.held)
			places.push_back(place);
	};
	if (n.kind == Kind::sum) {
		const bool over = o.holds(a.sum);
		if (over != r.over) {
			if (over)
				r.over = true;
			else
				r = reduce(o, a);
			return true;
		}
		if (over)
			return false;
		held(r.sum, r.parts.size());
		for (size_t i = 0; i < r.slices.size(); i++)
			if (n.slice < 0 || r.slices[i].name.slice == n.slice)
				held(r.slices[i], r.parts.size() + 1 + i);
		return false;
	}
	if (r.over)
		return false;
	if (r.gathers > 0 && n.at == here.shard)
		if (std::exchange(r.gathered, o.holds(part_name(a.sum.request, here.shard, a.round, a.sum.step))) != r.gathered)
			for (size_t i = 0; i < r.gathers; i++)
				places.push_back(i);
	for (auto it = std::lower_bound(r.of_shard.begin(), r.of_shard.end(), std::pair{ n.at, 0u }); it != r.of_shard.end() && it->first == n.at; ++it)
		held(r.parts[it->second], it->second);
	return false;
}

// A sum (or a sum's slice) it lacks comes two ways, both open as long as it lacks it: of a node that holds it, or made here
// of its parts. So its parts are asked for, each of its counterpart, and the sum besides, lazily (Want::lazy): a value like
// any other whose maker is this node, soon while each part it lacks is on its way (Asking::ask). Here, what is wanted at a
// place of it: a part, the sum, one of the sum's other slices
std::optional<Want> Sources::want_at(const Reduce &r, size_t place, HoldsUp up) const
{
	if (r.over)
		return std::nullopt;
	const auto want = [&](const Name &n, bool lazy = false) {
		Want w{ n, -1, lazy };
		w.holds_up = up;
		return w;
	};
	if (place < r.parts.size())
		return r.wants_part(place) ? std::optional(want(r.parts[place].name)) : std::nullopt;
	if (place == r.parts.size())
		return r.sum.held ? std::nullopt : std::optional(want(r.sum.name, true));
	const Reduce::Value &s = r.slices[place - r.parts.size() - 1];
	return s.held ? std::nullopt : std::optional(want(s.name));
}

// ---- of whom

Candidates Sources::of(const Want &w) const
{
	const Name &n = w.name;
	if (n.kind == Kind::request && rd.told)
			if (layout.is_node(x) && e.said.told.request() == rd.told->request() && e.said.rec.prompt)
	if (w.peer)
		return here.shard >= 0 ? graph.asked_of_stage(layout.stage(here.shard)) : Candidates{ .graph = &graph };
	Candidates c = graph.candidates(n);
	if (n.kind == Kind::request)	// every node: each that heard of the request has it
		c.made = { 0, layout.S, false };
	return c;
}

std::vector<int32_t> Sources::candidates(const Want &w, const Reading &) const
{
	std::vector<int32_t> out;
	for (int32_t x : of(w).list())
		if (candidate(x))
			out.push_back(x);
	if (candidate(w.hint) && std::find(out.begin(), out.end(), w.hint) == out.end())
		out.push_back(w.hint);
	return out;
}

std::vector<int32_t> Sources::near(const Want &w, uint32_t turn) const
{
	const Candidates c = of(w);
	const uint64_t begin = c.spread(turn);
	uint64_t places[near_most];
	int n = 0;
	bool round = false;
	for (uint64_t at = begin; n < near_most;) {
		std::optional<uint64_t> p = c.from(at);
		if (!p && !round) {
			round = true;
			p = c.from(0);
		}
		if (!p || (round && *p >= begin))
			break;
		places[n++] = *p;
		at = *p + 1;
	}
	std::sort(places, places + n);	// (their order, whoever asks: of those alike each asker takes the one at its turn)
	std::vector<int32_t> out;
	for (int k = 0; k < n; k++)
		if (const int32_t x = Candidates::at(places[k]); candidate(x))
			out.push_back(x);
	for (int32_t x : { c.also, w.hint })
		if (candidate(x) && std::find(out.begin(), out.end(), x) == out.end())
			out.push_back(x);
	return out;
}

Whom Sources::by_name(const Want &w, const Asked &a, uint32_t turn, int32_t but, int32_t but_on) const
{
	return w.hint < 0 && !w.peer && !(k == Kind::request && rd.told);
	const auto may = [&](int32_t x) {
		return x != but && !(but_on >= 0 && graph.listed_on(x, but_on)) && candidate(x) && !a.is_passed(x) && !(a.own_silent && x == a.own) &&
		       (!peers.ev.quiet(x, now) || peers.ev.ask_due(x, now));
	};
	const Candidates c = of(w);
	const uint64_t begin = c.spread(turn);
	Whom d;
	d.named = a.named;
	// The hint before any other: of the request itself, a node heard to say it has it, whether it answers yet or not (once
	// had, it has it); and then its requester, which has it
	const int32_t first[] = { w.hint, w.name.kind == Kind::request ? c.also : -1 };
	if (!d.named->begun) {
		*d.named = Candidates::Turn{ true, false, begin, begin };
		for (int32_t x : first)
			if (may(x)) {
				d.x = x;
				return d;
			}
	}
	for (int k = 0; k < skipped_most; k++) {
		const std::optional<int32_t> x = c.next(*d.named, begin);
		if (!x) {
			d.over = true;
			return d;
		}
		if (*x != first[0] && *x != first[1] && may(*x)) {
			d.x = *x;
			return d;
		}
	}
	return d;
}

// its place among the nodes of its stage as Graph::nodes_of_stage lists them: its shard's rank, then its place on the
// shard (by its own tables: at its home, wherever it is; of another stage's shard, past them all); off a shard, its id. The
// askers whose counterpart does not give (it is gone, or makes the value no more) are spread by it over the nodes that
// do (by their ids they would not be: a shard's nodes' ids are alike modulo the shards)
uint32_t Sources::place() const
{
	if (here.shard < 0)
		return (uint32_t)id;
	const int g = layout.stage(here.shard);
	const int32_t home = layout.home(id);
	return layout.stage(home) == g ? graph.listed_before(g, home) + (uint32_t)(id / layout.S) : graph.listed_before(g, (g + 1) * layout.P);
}

// Whether endpoint x holds a value by what it says: a node by its record; a requester its request, and the tokens it has.
// Those that do are asked alike, by the asker's place (Evidence::classified), whatever their records say of how far each is
bool Sources::holds(int32_t x, const Entry &e, const Name &n, const Reading &rd) const
{
	if (layout.is_requester(x))
		return e.said.told.request() == n.request && (n.kind == Kind::request || (n.kind == Kind::token && n.step < e.said.told.collected));
	const LaneRecord *r = rd.held_by(peers.ev, e, now);
	return r && graph.holds(e.self, *r, n);
}

void Sources::log_says(Far &far, int32_t x, const Reading &rd) const
{
	if (!layout.is_node(x) || x == id)
		return;
	const Entry *e = peers.ev.answering_entry(x, now);
	const LaneRecord *r = e ? rd.held_by(peers.ev, *e, now) : nullptr;
	const int g = r ? graph.logs_stage(e->self) : -1;
	far.says(x, g, g >= 0 ? r->log_to.shared : NONE);
}

int32_t Sources::counterpart(const Name &n) const
{
	return here.on_shard() ? graph.counterpart(n, here.shard, id) : -1;
}

bool Sources::stands_in(int32_t own, const Name &n) const
{
	return own >= 0 && !peers.ev.answering_entry(own, now) && graph.counterpart(n, here.shard, id, true) != own;
}

// One of the candidates that this turn is not through with (Asked::passed): no node is settled on for good, nor any judged
// to hold the value not.
//
// - the node that gives it: one that holds it by its own word or by a piece that came of it (Asked::from), if it is the
//   one asked, so that a value comes of one node while that one gives; one whose record says it holds it, a fact: the
//   one asked last, else the asker's counterpart, else another (giver); else that node of its word;
// - else the node an ask is left with (left_with), where asks are kept;
// - else the next of them all, by its name (by_name): one of them may hold it and its record not say so.
//
// That it was asked by name is held against no node: one that says since that it holds the value, or is to make it, is one
// of the above at once, whether the turn came past it or not. None left by name: the turn is over, and begins again
// (Asking::ask)
Whom Sources::whom(const Want &w, Asked &a, const Reading &rd, uint32_t turn, const Far *far) const
{
	if (w.said) {	// (of the node that says it has it, and of no other)
		a.own = -1;
		a.stands_in = false;
		const bool there = !a.is_passed(w.hint) && peers.ev.answering_entry(w.hint, now);
		return Whom{ there ? w.hint : -1, there };
	}
	const int32_t own = w.peer ? -1 : counterpart(w.name);	// (a log's value any node of the stage holds alike: no counterpart)
	a.own_silent = a.own_silent && own == a.own;
	a.own = own;
	a.stands_in = stands_in(a.own, w.name);
	const bool word = a.from >= 0 && a.from != id && !a.is_passed(a.from) && peers.ev.answering_entry(a.from, now) && peers.ev.life_heard(a.from) == a.from_life;
	if (word && a.from == a.to)
		return Whom{ a.from, true };
	const auto gives = [&](int32_t x) {
		const Entry *e = candidate(x) && !a.is_passed(x) ? peers.ev.answering_entry(x, now) : nullptr;
		return e && holds(x, *e, w.name, rd);
	};
	for (int32_t x : { a.to, a.own, giver(w, a, rd, turn, far) })
		if (x >= 0 && gives(x))
			return Whom{ x, true };
	if (verify && far && (w.name.kind == Kind::handed || w.name.kind == Kind::sum))	// none of its candidates says it holds it
		if (const std::vector<int32_t> xs = candidates(w, rd); std::any_of(xs.begin(), xs.end(), gives)) {
			net.log(std::format("node {}: it finds none that holds {}, and one says so", id, w.name.str()));
			std::abort();
		}
	if (word)
		return Whom{ a.from, true };
	if (const Whom m = switches.asks_kept ? left_with(w, a, rd, turn, far) : Whom{}; m.x >= 0)
		return m;
	return by_name(w, a, turn);
}

// another that says it holds the value. What a stage's nodes log alike, by how far each one's log is (Far): the first on from
// the asker's place, those whose log has just come to it before those farther, so that many askers take many of them, and the
// farthest, whom those behind ask, are asked last. Any other value, of its candidates near the asker's place (near), from
// the asker's turn on.
//
// Every node whose record says it holds the value is found, whichever is taken: the logs that hold it are those of the stage
// that makes it (a sum: that adds it) and, of what a stage hands on, of the next, which takes it; and how far each node's is
// the order has as its record says it (log_says). A value to fill its own stage's log is taken of that stage's first
int32_t Sources::giver(const Want &w, const Asked &a, const Reading &rd, uint32_t turn, const Far *far) const
{
	const Name &n = w.name;
	const auto gives = [&](int32_t x) {
		const Entry *e = candidate(x) && !a.is_passed(x) ? peers.ev.answering_entry(x, now) : nullptr;
		return e && holds(x, *e, n, rd);
	};
	if (far && (n.kind == Kind::handed || n.kind == Kind::sum)) {	// what every node of a stage logs alike
		const int own = here.shard >= 0 ? layout.stage(here.shard) : -1, made = n.kind == Kind::handed ? n.at : graph.adding_stage(n.at, n.round);
		const int taken = n.kind == Kind::handed && made + 1 < layout.G ? made + 1 : -1;
		const int first = w.peer && own == taken ? taken : made;
		const int32_t from = (int32_t)(turn * (uint32_t)layout.P % (uint32_t)layout.N);
		// what no step waits for: of one that is asked for none of it yet, while fewer give than are to at once; else of the
		// one that is asked for the least
		const std::map<int32_t, int> given = in_bulk(w);
		std::pair<int, int32_t> least{ INT_MAX, -1 };
		for (const auto &[x, much] : given)
			if (gives(x))
				least = std::min(least, { much, x });
		if (given.size() < (size_t)terms.link.givers_at_once() || least.second < 0)
			for (int s : { first, first == made ? taken : made })
				if (const int32_t x = s < 0 ? -1 : far->holder(s, n.step, from, [&](int32_t y) { return !given.count(y) && gives(y); }); x >= 0)
					return x;
		return least.second;
	}
	Choice givers(a.to, a.own);
	for (int32_t x : near(w, turn))
		givers.add(x, gives(x));
	return least_asked(w, givers, turn).node;
}

// What no step waits for is wanted several at once, and asked of as many nodes at once as the link down takes links up: each
// gives one after another, and none has its link up idle while another has more to give. How many each is asked for now, of
// all this node's owners (of what a step waits for: none is counted)
std::map<int32_t, int> Sources::in_bulk(const Want &w) const
{
	std::map<int32_t, int> of;
	if (w.of != Class::step)
		for (const Fetch *f : asks)
			for (const auto &[x, n] : f->in_bulk())
				of[x] += n;
	return of;
}

// ... of several alike the one that is asked for the least, and none beside them once they are enough, if one of them will do
Classified Sources::least_asked(const Want &w, const Choice &c, uint32_t turn) const
{
	if (w.of == Class::step)
		return c.take(turn);
	const std::map<int32_t, int> of = in_bulk(w);
	const bool enough = of.size() >= (size_t)terms.link.givers_at_once();
	return c.take(turn, [&](int32_t x) {
		const auto n = of.find(x);
		return n != of.end() ? n->second : enough ? INT_MAX : 0;
	});
}

// its counterpart while it is to make the value soon; else another that is to, the farthest first
Whom Sources::left_with(const Want &w, const Asked &a, const Reading &rd, uint32_t turn, const Far *far) const
{
	const Name &n = w.name;
	Whom best;
	const auto take = [&](int32_t x) {	// (of those alike the first)
		if (x >= 0 && candidate(x) && !a.is_passed(x))
			if (const Maker m = to_make(x, n, a, rd); m > best.maker)
				best = Whom{ x, false, m };
		return best.maker == Maker::soon;
	};
	if (take(a.to) || take(a.own))
		return best;
	if (far && (n.kind == Kind::handed || n.kind == Kind::sum) && !w.peer)
		far->nearest(graph.made_on(n).stage, n.step, [&](int32_t x) { return take(x) || best.maker == Maker::later; });
	else {
		Choice makers(a.to, a.own);
		for (int32_t x : near(w, turn))
			if (!a.is_passed(x))
				makers.add(x, (int)to_make(x, n, a, rd));
		if (const Classified c = least_asked(w, makers, turn); c.node >= 0)
			best = Whom{ c.node, false, (Maker)c.kind };
	}
	return best;
}

// ---- asks kept: the node that is to make a value

// Asks kept (Switches::asks_kept): a value is asked of the node that is to make it before any node has it, and that node
// keeps the ask and gives the value the moment it has it. In a pipeline that flows the node that takes a value waits for
// the one that makes it, so most values are asked before they are: kept, an ask costs the value one trip from the moment
// it is made; not kept, the asker finds it at its next turn through the candidates.
//
// That a node will make a value is a forecast: its record says where it stands, not that what it waits for will come.
// So it decides nothing but where an ask waits. A node that holds the value is asked before any that is to make it
// (whom), and while an ask waits here the asker goes on looking for a holder, as fast as without asks kept if this node is
// behind others of its stage (Asking::ask). Without them every ask is of a node that may hold the value now, each candidate
// in its turn, and a request is as right and only slower.

// node x makes a value, by its record (Graph::makes; soon: Graph::makes_soon)
// (one not told of the lane's admission yet works from the request's start: the ask tells it)
bool Sources::makes(int32_t x, const Entry &e, const Name &n, const Reading &rd, bool soon) const
{
	if (!layout.is_node(x))
		return false;
	auto by = [&](const LaneRecord &r) { return soon ? graph.makes_soon(x, e.self, r, n) : graph.makes(x, e.self, r, n); };
	if (n.kind == Kind::rows)	// made by the layout alone
		return by(at_start);
	const LaneRecord *r = rd.made_by(peers.ev, x, now);	// (of no lane: as one at a request's start)
	return r && by(*r);
}

// what node x is to a value it does not hold, by its record
Maker Sources::maker(int32_t x, const Entry &e, const Name &n, const Reading &rd) const
{
	return holds(x, e, n, rd) ? Maker::no : makes(x, e, n, rd, true) ? Maker::soon : makes(x, e, n, rd) ? Maker::later : Maker::no;
}

// What candidate k is as the node an ask for a value no node is known to hold is left with: one that is to make it soon
// before one that is to later (Graph::makes_soon). The asker's counterpart by the layout (own) that answers and has said
// nothing of the lane is by the layout about to make it, until it says otherwise, so that a request's first value is
// asked of it and which other nodes the asker happens to have heard does not take it from the node the layout gives it.
//
// One that stands in for a node taken as gone and has not answered (Asked::stands_in) is by the roster alone, which
// is no evidence: of many nodes gone at once the roster says for long that they are where they were. So one that answers
// and is to make the value is asked before it, and it is asked whether it is there (Asking::ask), so that the next value
// goes to it once it is; with no other to ask it is asked for the value itself. The layout's own that has not answered
// is asked for the value all the same: at a request's start no node has heard another, and those that wait would all go
// to the few they happen to have heard. Either is taken to make it no more in this turn if it says nothing in an answer's
// time (Asked::own_silent), until it says it does.
//
// A node asked once (Settings::asked_once) is heard once a poll period, and the step wanted moves on meanwhile: what it
// said before the asker began to lack the value (Asked::lacked_since) says less than it has done, never more. So the
// asker's counterpart is taken as to make the value soon until what it said since says later: a record puts the layout's
// node behind another only if it is no older than the want
Maker Sources::to_make(int32_t x, const Name &n, const Asked &a, const Reading &rd) const
{
	const Entry *e = peers.ev.answering_entry(x, now);
	if (!e)
		return x != a.own || a.own_silent || peers.ev.quiet(x, now) ? Maker::no : a.stands_in ? Maker::unheard : Maker::soon;
	const Maker m = maker(x, *e, n, rd);
	return m == Maker::later && x == a.own && rd.told && switches.asked_once && e->echo < a.lacked_since ? Maker::soon : m;
}

// The asker's counterpart by the layout is there, in this turn, and is to make the value soon, by what it said
// (to_make). While it is, its forecast is gone by though another node holds the value: for a poll period from when one
// was first seen to (Asking::ask)
bool Sources::own_makes_soon(const Want &w, const Asked &a, const Reading &rd) const
{
	if (!switches.asks_kept || a.own < 0 || !rd.told || a.is_passed(a.own))
		return false;
	return peers.ev.answering_entry(a.own, now) && to_make(a.own, w.name, a, rd) == Maker::soon;
}

// A value came, or was made here: what was made with it (Graph::made_together) and is lacked still is late once an
// answer's time has gone by, for its maker had it when this one was made. From then it is asked for each time (Asking::ask).
// Of each of a step's values the lane's run put since the node last asked (Run::step_values_put), before it asks
void Sources::expect_made_with(Fetch &in, const Name &n) const
{
	if (!switches.asked_once)
		return;
	const uint64_t late = now + times.ask_again(terms.link);
	for (auto &[m, a] : in.asked)
		if ((a.late_at == 0 || a.late_at > late) && graph.made_together(n, m)) {
			a.late_at = late;
			in.looked_by(a, late);
		}
}

}	// namespace protocol
