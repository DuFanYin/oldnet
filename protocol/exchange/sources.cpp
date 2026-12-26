// Where a value comes from: by which names an owner's needs are asked, what a node's record says of a name, a name's
// candidates and whom of them it is asked of now.
#include "protocol/exchange/sources.h"

#include <algorithm>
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
			Reduce r = reduce(o, g.round);
			r.way = way(o, r);
			for (size_t i = 0; i < r.places(); i++)
				if (const std::optional<Want> w = want_at(r, i, g.holds_up))
					add(*w);
		} else
			for (const Want &w : routes(o, g))
				add(w);
	return out;
}

// the names a need is asked by, as things are: by which values are held and which are coming (reads_value says which names it
// looks at), and by what is heard of the nodes that may give them (reads_node)
std::vector<Want> Sources::routes(const Owner &o, const Need &g) const
{
	using Of = Need::Of;
	std::vector<Want> out;
	const RequestId &request = o.reading().told->request();
	switch (g.of) {
	case Of::request: want(o, out, request_name(request)); break;
	case Of::jobs:
		for (const auto &[n, s] : o.out.jobs)	// likely of who asked
			if (!s.making)
				for (const Name &m : o.made_of(n))
					want(o, out, m, s.from);
		break;
	case Of::copies:
	case Of::kv_cache:
		if (const std::optional<Name> n = o.named(g, here))
			out.push_back(Want{ *n });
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
		w.of = g.of == Of::copies || g.of == Of::kv_cache || g.of == Of::log ? Class::bulk : Class::step;
	}
	return out;
}

// a group looks at whether n is held, or coming: the request; the tokens and what the last stage hands on, of which
// its jobs are made; the snapshots; the parts and the sums of its all-reduce, and their slices; its one value
bool Sources::reads_value(const Need &g, const Name &n) const
{
	using Of = Need::Of;
	switch (g.of) {
	case Of::request: return n.kind == Kind::request;
	case Of::jobs: return n.kind == Kind::token || (n.kind == Kind::handed && n.at == graph.LAST());
	case Of::copies:
	case Of::kv_cache: return n.kind == Kind::snapshot;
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

// ... and at what is heard of node x: of its shard's nodes, for the KV cache to take. (An all-reduce, of the nodes that may
// give a part or the sum: heard_other)
bool Sources::reads_node(const Need &g, int32_t x) const { return g.of == Need::Of::kv_cache && graph.listed_on(x, here.shard); }

// Laid out anew if the lane's own state or the process's is other than it was laid out by, but that an all-reduce asked for
// already stays as it is kept while what the others' records are read by is the same (Owner::asked_serial); then each need
// brought up to what changed: an all-reduce its values that did (Reduce), any other made anew if a value it looks at is one
// whose being held changed, that began to come or comes no more, or a node it reads is one of which what is heard changed
// (heard: as it said, or by time alone). The same as wants gives, each time: with Settings::verify it is compared
void Sources::say_wants(Owner &o, Wanted &w, bool anew, const std::vector<Name> &held, const std::vector<Name> &coming,
			const std::vector<Peers::Changed> &heard) const
{
	const Reading rd = o.reading();
	std::vector<char> fresh;	// by need: its all-reduce is as things are now
	if (anew) {
		std::vector<Wanted::Routed> was = std::exchange(w.needs, {});
		if (std::exchange(w.by, o.asked_serial) != o.asked_serial)
			was.clear();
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
			if ((anew || std::any_of(held.begin(), held.end(), reads) || std::any_of(coming.begin(), coming.end(), reads) ||
			     std::any_of(heard.begin(), heard.end(), [&](const Peers::Changed &h) { return (h.lane < 0 || h.lane == rd.lane) && reads_node(g.need, h.x); })) &&
			    f.want(i, routes(o, g.need)))
				g.judge_anew();
			continue;
		}
		Reduce &r = *g.reduce;
		places.clear();
		bool other = anew;
		if (!fresh[i]) {
			for (const Name &n : held)
				other |= reads(n) && held_other(o, g.need.round, r, n, places);
			other |= std::any_of(coming.begin(), coming.end(), reads);
			for (const Peers::Changed &h : heard)	// (of the steps of an all-reduce, a record says by the step: Graph::steps_other)
				if ((h.lane < 0 || h.lane == rd.lane) && h.steps.has(g.need.step))
					other |= heard_other(r, g.need.round, h.x, rd);
		}
		if (!other)
			continue;
		// by another way every place may want something else; by the same, those whose value is held or lacked since
		const auto at = [&](size_t p) {
			if (!f.want(i, p, want_at(r, p, g.need.holds_up)))
				return;
			if (p < g.of.size())
				g.of[p] = {};
			g.judged = false;
		};
		const Reduce::Way by = way(o, r);
		if (std::exchange(r.way, by) != by || anew) {
			f.places_are(i, r.places());
			for (size_t p = 0; p < r.places(); p++)
				at(p);
		} else
			for (size_t p : places)
				at(p);
	}
	f.said();
	if (verify && f.wants() != wants(o)) {
		net.log(std::format("node {}: lane {}: what it kept of what it wants is other than what it wants", id, rd.lane));
		std::abort();
	}
}

// (what it makes itself when asked, it asks of no one: a step's rows of the tables its own storage holds)
void Sources::want(const Owner &o, std::vector<Want> &out, const Name &n, int32_t hint) const
{
	if (!o.holds(n) && !o.makes_on_demand(n))
		out.push_back(Want{ n, hint });
}

Says Sources::says(int32_t x, const Name &n, const Reading &rd) const
{
	const Entry *e = x == id ? nullptr : peers.ev.answering_entry(x, now);
	if (!e)
		return Says::nothing;
	if (n.kind == Kind::sum)
		return holds(x, *e, n, rd) ? Says::holds : Says::nothing;
	if (holds(x, *e, n, rd))
		return Says::holds;
	return !switches.asks_kept ? Says::nothing : makes(x, *e, n, rd, true) ? Says::makes_soon : makes(x, *e, n, rd) ? Says::makes : Says::nothing;
}

void Sources::most_said(Reduce::Value &v, const Reading &rd) const
{
	v.most = Says::nothing;
	v.by = -1;
	for (int32_t x : graph.candidates(v.name))
		if (const Says s = says(x, v.name, rd); s > v.most) {
			v.most = s;
			v.by = x;
			if (s == Says::holds)
				break;
		}
}

// (one that said the most and says less: another may say as much)
bool Sources::said_other(Reduce::Value &v, int32_t x, const Reading &rd) const
{
	const Says was = v.most, s = says(x, v.name, rd);
	if (s > was) {
		v.most = s;
		v.by = x;
	} else if (x == v.by && s < was)
		most_said(v, rd);
	return v.most != was;
}

int32_t Sources::log_said(int32_t x, const Reading &rd) const
{
	if (!here.on_shard() || rd.lane < 0 || x == id || !layout.is_node(x))
		return NONE;
	const Entry *e = peers.ev.answering_entry(x, now);
	if (!e || e->self.role || e->self.shard < 0 || e->self.shard >= layout.S || layout.stage(e->self.shard) != layout.stage(here.shard))
		return NONE;
	const LaneRecord *r = rd.held_by(peers.ev, x, *e, now);
	return r ? r->log_to.shared : NONE;
}

int32_t Sources::log_heard(const Reading &rd) const
{
	int32_t most = NONE;
	if (!here.on_shard() || rd.lane < 0)
		return most;
	for (int32_t x : graph.nodes_of_stage(layout.stage(here.shard)))
		most = std::max(most, log_said(x, rd));
	return most;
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
	const Reading rd = o.reading();
	const int rank = o.sliced(a.stage, a.round, a.sum.step) ? layout.rank(here.shard) : -1;
	const auto value = [&](const Name &n) {
		Reduce::Value v;
		v.name = rank >= 0 ? slice_name(n, rank) : n;
		v.held = o.holds(v.name);
		return v;
	};
	r.sum = value(a.sum);
	if (!r.sum.held)
		most_said(r.sum, rd);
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
	parts_wanted(r, rd);
	for (const Name &p : rank >= 0 ? a.parts : std::vector<Name>{})
		if (const int k = layout.rank(p.at); k != rank) {
			Reduce::Value v;
			v.name = slice_name(a.sum, k);
			v.held = o.holds(v.name);
			r.slices.push_back(v);
		}
	return r;
}

// what is said of each part it wants, and of how many it is what
void Sources::parts_wanted(Reduce &r, const Reading &rd) const
{
	r.lacked = {};
	for (size_t i = 0; i < r.parts.size(); i++)
		if (r.wants_part(i)) {
			most_said(r.parts[i], rd);
			r.lacked[(size_t)r.parts[i].most]++;
		}
}

// The being held of n, a value of this all-reduce (reads_value), changed: of the whole sum, of a slice of it (or of every one, cut
// of the whole), of a part. places: where, of its places, what is wanted may be other. Whether anything here is
bool Sources::held_other(const Owner &o, const Round &a, Reduce &r, const Name &n, std::vector<size_t> &places) const
{
	const auto held = [&](Reduce::Value &v, size_t place) {
		if (std::exchange(v.held, o.holds(v.name)) != v.held)
			places.push_back(place);
	};
	if (n.kind == Kind::sum) {
		const bool over = o.holds(a.sum);
		if (over != r.over) {
			const Reduce::Way by = r.way;
			const size_t was = r.places();
			if (over)
				r.over = true;
			else
				r = reduce(o, a);
			r.way = by;
			for (size_t p = 0; p < std::max(was, r.places()); p++)
				places.push_back(p);
			return true;
		}
		if (over)
			return false;
		held(r.sum, r.parts.size());
		if (!r.sum.held && !places.empty())
			most_said(r.sum, o.reading());
		for (size_t i = 0; i < r.slices.size(); i++)
			if (n.slice < 0 || r.slices[i].name.slice == n.slice)
				held(r.slices[i], r.parts.size() + 1 + i);
		return !places.empty();
	}
	if (r.over)
		return false;
	bool other = false;
	if (r.gathers > 0 && n.at == here.shard)
		if (std::exchange(r.gathered, o.holds(part_name(a.sum.request, here.shard, a.round, a.sum.step))) != r.gathered) {
			parts_wanted(r, o.reading());
			for (size_t i = 0; i < r.gathers; i++)
				places.push_back(i);
			other = true;
		}
	for (auto it = std::lower_bound(r.of_shard.begin(), r.of_shard.end(), std::pair{ n.at, 0u }); it != r.of_shard.end() && it->first == n.at; ++it) {
		Reduce::Value &v = r.parts[it->second];
		const bool wanted = r.wants_part(it->second);
		held(v, it->second);
		if (const bool wants = r.wants_part(it->second); wants != wanted) {
			if (wants)
				most_said(v, o.reading());
			r.lacked[(size_t)v.most] += wants ? 1 : -1;
			other = true;
		}
	}
	return other;
}

// What is heard of node x changed: for the parts of the shards it is asked for the values of (Graph::each_shard_of), and
// the sum, if one of those is of the stage that adds it. Whether what is said of any at most is other for it
bool Sources::heard_other(Reduce &r, const Round &a, int32_t x, const Reading &rd) const
{
	if (r.over)
		return false;
	bool other = false, adds = false;
	const int g = graph.adding_stage(a.stage, a.round);
	graph.each_shard_of(x, [&](int32_t q) {
		adds = adds || layout.stage(q) == g;
		for (auto it = std::lower_bound(r.of_shard.begin(), r.of_shard.end(), std::pair{ q, 0u }); it != r.of_shard.end() && it->first == q; ++it) {
			Reduce::Value &v = r.parts[it->second];
			if (!r.wants_part(it->second))
				continue;
			const Says was = v.most;
			if (said_other(v, x, rd)) {
				r.lacked[(size_t)was]--;
				r.lacked[(size_t)v.most]++;
				other = true;
			}
		}
	});
	return (adds && !r.sum.held && said_other(r.sum, x, rd)) || other;
}

// A sum (or a sum's slice) it lacks comes two ways: of a node that holds it, or made here of its parts. Its parts, while
// each it lacks is held by a node that answers or is to be made soon by one (the layout's way: each of its counterpart;
// an ask may wait at a node that is to make the part: asks kept, below), so that the parts on their way are not left
// for the sum as the first node of the stage is past the all-reduce, and that node is not asked by every other of the
// stage at once. While a part is only to come the sum is wanted too, lazily: asked of a node that holds it once one has
// held it for a poll period (Asking::ask). That ask is kept whether a node holds the sum at the moment or not: the period
// is of the parts' forecast, and a holder that falls quiet a moment, asked by many, does not begin it again. With a
// part no node that answers holds or is to make soon (one past the step keeps no part but the handoff's) and the sum
// held: the sum alone, of a node known to hold it. The sum that has begun to come stays while it is held there. With a
// part neither held nor to be made by a node known, and no node known to hold the sum: the parts, and the sum too,
// asked of its candidates in turn: one of them may hold it
Reduce::Way Sources::way(const Owner &o, const Reduce &r) const
{
	using Way = Reduce::Way;
	if (r.over || r.sum.held)
		return Way::none;
	const auto [nothing, later, soon, held] = r.lacked;
	if (r.sum.most == Says::holds && (nothing + later > 0 || o.in.coming.count(r.sum.name)))
		return Way::sum;
	// a part neither held nor to be made: the sum is looked for. Each part held or to come, and one only to come: both
	// ways stay open, the parts waited for and the sum asked of who holds it once that has lasted (lazy)
	return nothing > 0 ? Way::both : later + soon > 0 ? Way::parts_then_sum : Way::parts;
}

// what is wanted at a place of it: a part, the sum, one of the sum's other slices
std::optional<Want> Sources::want_at(const Reduce &r, size_t place, HoldsUp up) const
{
	using Way = Reduce::Way;
	if (r.over)
		return std::nullopt;
	const auto want = [&](const Name &n, bool lazy = false) {
		Want w{ n, -1, lazy };
		w.holds_up = up;
		return w;
	};
	if (place < r.parts.size())
		return r.way >= Way::parts && r.wants_part(place) ? std::optional(want(r.parts[place].name)) : std::nullopt;
	if (place == r.parts.size())
		return r.way == Way::sum || r.way >= Way::parts_then_sum ? std::optional(want(r.sum.name, r.way == Way::parts_then_sum)) : std::nullopt;
	const Reduce::Value &s = r.slices[place - r.parts.size() - 1];
	return s.held ? std::nullopt : std::optional(want(s.name));
}

// ---- of whom

// The nodes a value is asked of: its candidates by the graph (the layout, and where each node said it is and what it
// holds: Graph::candidates); of the request, any node that said it has it (once had, it has it: what it said first will
// do); and the hint. But itself, and a requester not heard yet (its address comes with what it sends)
std::vector<int32_t> Sources::candidates(const Want &w, const Reading &rd) const
{
	const Name &n = w.name;
	if (w.peer) {	// to fill its stage's log: the stage's nodes, and those that left it and hold what they made there
		std::vector<int32_t> out;
		if (here.shard >= 0)
			for (int32_t x : graph.asked_of_stage(layout.stage(here.shard)))
				if (candidate(x))
					out.push_back(x);
		return out;
	}
	if (of_table(w, rd)) {
		std::vector<int32_t> out;
		for (int32_t x : graph.candidates(n))
			if (candidate(x))
				out.push_back(x);
		return out;
	}
	std::vector<int32_t> xs = graph.candidates(n).list();
	if (n.kind == Kind::request && rd.lane >= 0)
		for (const auto &[x, e] : peers.ev.seen)
			if (layout.is_node(x) && (int)e.said.size() > rd.lane && e.said[(size_t)rd.lane].told.admission == rd.told->admission && e.said[(size_t)rd.lane].rec.prompt)
				xs.push_back(x);
	if (w.hint >= 0)
		xs.push_back(w.hint);
	std::vector<int32_t> out;
	for (int32_t x : xs)
		if (candidate(x) && std::find(out.begin(), out.end(), x) == out.end())
			out.push_back(x);
	return out;
}

bool Sources::of_table(const Want &w, const Reading &rd) const
{
	const Kind k = w.name.kind;
	return w.hint < 0 && !w.peer && !(k == Kind::request && rd.lane >= 0);
}

template <class F> bool Sources::any_candidate(const Want &w, const Reading &rd, F &&f) const
{
	if (!of_table(w, rd))
		return std::ranges::any_of(candidates(w, rd), f);
	for (int32_t x : graph.candidates(w.name))
		if (candidate(x) && f(x))
			return true;
	return false;
}

bool Sources::is_candidate(const Want &w, const Reading &rd, int32_t x) const
{
	return any_candidate(w, rd, [x](int32_t y) { return y == x; });
}

// its place among the nodes of its stage as Graph::nodes_of_stage lists them: its shard's rank, then its place on the
// shard; off a shard, its id. The askers whose counterpart does not give (it is absent, or makes the value no more) are
// spread by it over the nodes that do (by their ids they would not be: a shard's nodes' ids are alike modulo the
// shards)
uint32_t Sources::place() const
{
	if (here.shard < 0)
		return (uint32_t)id;
	const std::vector<int32_t> &ns = graph.nodes_of_stage(layout.stage(here.shard));
	return (uint32_t)(std::find(ns.begin(), ns.end(), id) - ns.begin());
}

// Whether node x gives a value by its record, and its rank among those that do ({ 0, 0 }: it does not): it holds it.
// Those alike are asked by the asker's place (Evidence::classified), whatever their records say of how far each is. A
// snapshot is held on its shard and off it (the storages that keep the shard's checkpoints): of one off it first, whose
// link up carries no step's values
std::pair<int, int32_t> Sources::gives(int32_t x, const Entry &e, const Name &n, const Reading &rd) const
{
	return { holds(x, e, n, rd) ? 1 : 0, n.kind == Kind::snapshot && !graph.listed_on(x, n.at) ? 1 : 0 };
}

bool Sources::holds(int32_t x, const Entry &e, const Name &n, const Reading &rd) const
{
	if (layout.is_requester(x)) {
		const Told *t = e.said.empty() ? nullptr : &e.said.front().told;
		return t && t->request() == n.request && (n.kind == Kind::request || (n.kind == Kind::token && n.step < t->collected));
	}
	const LaneRecord *r = rd.held_by(peers.ev, x, e, now);
	return r && graph.holds(e.self, *r, *rd.told, n);
}

	return graph.counterpart(n, here.shard, id, [&](int32_t x, int32_t q) { return x != id && graph.on(x, q) && !peers.ev.absent(x, now); });
}

bool Sources::stands_in(int32_t own, const Name &n) const
{
	return own >= 0 && !peers.ev.answering_entry(own, now) &&
	       graph.counterpart(n, here.shard, id, [&](int32_t x, int32_t q) { return x != id && graph.on(x, q); }) != own;
}

Asked::Known Sources::known(int32_t x, const Name &n, const Reading &rd) const
{
	const Entry *e = peers.ev.answering_on(x, rd.lane, now);
	Asked::Known k{ x, layout.is_node(x) ? peers.serial[(size_t)x] : 0, e != nullptr, !e && !peers.ev.quiet(x, now), { 0, 0 }, Maker::no };
	if (e) {
		k.gives = gives(x, *e, n, rd);
		k.maker = maker(x, *e, n, rd);
	}
	return k;
}

// The candidates in a turn, those that say they hold the value first: no node is settled on for good, nor any judged to
// hold it not. Of those this turn is not through with (Asked::passed):
//
// - the node that gives it: one that holds it by its own word or by a piece that came of it (Asked::from), if it is the
//   one asked, so that a value comes of one node while that one gives; one whose record says it holds it (gives), a
//   fact, of several as Evidence::classified has it (the one asked last, the asker's counterpart, by the asker's
//   place); that node of its word, though not asked last. A word or a piece is a fact of the life it came in, and of a
//   node that answers. No node that is only to make the value is among them, whatever it says: what a node will do is no
//   reason to ask it before one that has the value, nor in place of looking for one;
// - else the node an ask is left with (to_make), where asks are kept;
// - else the next of them all, by its name: one of them may hold it and its record not say so. One that does not answer
//   is passed over until an ask of it is due (Evidence::next_in_turn).
//
// None: the turn is over, and begins again (Asking::ask)
Whom Sources::pick(const Want &w, const Asked &a, const std::vector<Asked::Known> &known, const Reading &rd, uint32_t turn) const
{
	const bool word = a.from >= 0 && a.from != id && !a.is_passed(a.from) && peers.ev.answering_entry(a.from, now) && peers.ev.life_heard(a.from) == a.from_life;
	if (word && a.from == a.to)
		return Whom{ a.from, true, false };
	Choice givers(a.to, a.own), makers(a.to, a.own);
	NextInTurn next(a.to, w.hint, turn, known.size());
	for (const Asked::Known &k : known) {
		const bool in_turn = !a.is_passed(k.x);
		if (in_turn) {
			if (k.answers)
				givers.add(k.x, k.gives);
			if (switches.asks_kept)
				makers.add(k.x, { (int)to_make(k, a, rd), 0 });
		}
		next.add(k.x, in_turn && (k.answers || k.silent || peers.ev.ask_due(k.x, now)));
	}
	if (const int32_t x = givers.take(turn).node; x >= 0)
		return Whom{ x, true, false };
	if (word)
		return Whom{ a.from, true, false };
	if (const int32_t x = makers.take(turn).node; x >= 0)
		return Whom{ x, false, true };
	return Whom{ next.take(), false, false };
Whom Sources::whom_anew(const Want &w, Asked &a, const Reading &rd, uint32_t turn) const
{
	a.own = here.on_shard() ? graph.counterpart(w.name, here.shard, id) : -1;
	a.own = w.peer ? -1 : counterpart(w.name);	// (a log's value any node of the stage holds alike: no counterpart)
	a.stands_in = stands_in(a.own, w.name);
	a.peer = w.peer;
	a.xs = candidates(w, rd);
	std::vector<Asked::Known> of;
	for (int32_t x : a.xs)
		of.push_back(known(x, w.name, rd));
	return pick(w, a, of, rd, turn);
}

// What each candidate is to the name is kept with its ask (Asked::Known) where its candidates are the layout's and the
// graph's alone: a step's values and the tables' rows, of a lane, with no node named as likely to hold it. (A
// snapshot's, a request's and a token's are also who said so, or a requester heard of: made each time)
Whom Sources::whom(const Want &w, Asked &a, const Reading &rd, uint32_t turn, uint64_t asked_serial) const
{
	const Kind kind = w.name.kind;
	if (rd.lane < 0 || w.hint >= 0 || !(kind == Kind::handed || kind == Kind::part || kind == Kind::sum || kind == Kind::rows)) {
		a.known.clear();
		a.known_by = 0;
		return whom_anew(w, a, rd, turn);
	}
	a.own = w.peer ? -1 : counterpart(w.name);
	a.stands_in = stands_in(a.own, w.name);
	if (a.known_by != asked_serial || a.peer != w.peer) {
		a.known_by = asked_serial;
		a.peer = w.peer;
		a.own = here.on_shard() ? graph.counterpart(w.name, here.shard, id) : -1;
		a.xs = candidates(w, rd);
		a.known.clear();
		for (int32_t x : a.xs)
			a.known.push_back(known(x, w.name, rd));
	} else
		for (Asked::Known &k : a.known)
			if (k.serial != peers.serial[(size_t)k.x])
				k = known(k.x, w.name, rd);
	const Whom d = pick(w, a, a.known, rd, turn);
	if (verify) {
		Asked b = a;
		if (whom_anew(w, b, rd, turn) != d || b.xs != a.xs || b.own != a.own || b.stands_in != a.stands_in) {
			net.log(std::format("node {}: lane {}: what it kept of the candidates of {} is other than what is heard of them", id, rd.lane, w.name.str()));
			std::abort();
		}
	}
	return d;
}

// ---- asks kept: the node that is to make a value

// Asks kept (Switches::asks_kept): a value is asked of the node that is to make it before any node has it, and that node
// keeps the ask and gives the value the moment it has it. In a pipeline that flows the node that takes a value waits for
// the one that makes it, so most values are asked before they are: kept, an ask costs the value one trip from the moment
// it is made; not kept, the asker finds it at its next turn through the candidates.
//
// That a node will make a value is a forecast: its record says where it stands, not that what it waits for will come.
// So it decides nothing but where an ask waits. A node that holds the value is asked before any that is to make it
// (pick), and while an ask waits here the asker goes on looking for a holder, a candidate
// a poll period (Asking::ask). Without asks kept every ask is of a node that may hold the value now, each candidate in
// its turn, and a request is as right and only slower.

// node x makes a value, by its record (Graph::makes; soon: Graph::makes_soon)
// (one not told of the lane's admission yet works from the attempt's start: the ask tells it)
bool Sources::makes(int32_t x, const Entry &e, const Name &n, const Reading &rd, bool soon) const
{
	if (!layout.is_node(x))
		return false;
	auto by = [&](const LaneRecord &r, const Told &told) { return soon ? graph.makes_soon(x, e.self, r, told, n) : graph.makes(x, e.self, r, told, n); };
	if (n.kind == Kind::rows)	// made by the layout alone
		return by(at_start, Told{});
	const LaneRecord *r = rd.made_by(peers.ev, x, now);	// (of no lane: as one at a request's start)
	return r && by(*r, *rd.told);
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
// One that stands in for a node taken as absent and has not answered (Asked::stands_in) is by the roster alone, which
// is no evidence: of many nodes gone at once the roster says for long that they are where they were. So one that answers
// and is to make the value is asked before it, and it is asked whether it is there (Asking::ask), so that the next value
// goes to it once it is; with no other to ask it is asked for the value itself. The layout's own that has not answered
// is asked for the value all the same: at a request's start no node has heard another, and those that wait would all go
// to the few they happen to have heard. Either is passed if it says nothing in an answer's time.
//
// A node asked once (Settings::asked_once) is heard once a poll period, and the step wanted moves on meanwhile: what it
// said before the asker began to lack the value (Asked::lacked_since) says less than it has done, never more. So the
// asker's counterpart is taken as to make the value soon until what it said since says later: a record puts the layout's
// node behind another only if it is no older than the want
Maker Sources::to_make(const Asked::Known &k, const Asked &a, const Reading &rd) const
{
	if (!k.answers)
		return k.x != a.own || !k.silent ? Maker::no : a.stands_in ? Maker::unheard : Maker::soon;
	if (k.maker == Maker::later && k.x == a.own && rd.lane >= 0 && switches.asked_once)
		if (const Heard *h = peers.ev.fresh_said(k.x, rd.lane, now); !h || h->echo < a.lacked_since)
			return Maker::soon;
	return k.maker;
}

// The asker's counterpart by the layout is there, in this turn, and is to make the value soon, by what it said
// (to_make). While it is, its forecast is gone by though another node holds the value: for a poll period from when one
// was first seen to (Asking::ask)
bool Sources::own_makes_soon(const Want &w, const Asked &a, const Reading &rd) const
{
	if (!switches.asks_kept || a.own < 0 || rd.lane < 0 || a.is_passed(a.own))
		return false;
	const Asked::Known k = known(a.own, w.name, rd);
	return k.answers && to_make(k, a, rd) == Maker::soon;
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
		if ((a.late_at == 0 || a.late_at > late) && graph.made_together(n, m))
			a.late_at = late;
}

bool Sources::gone(const Want &w, const Reading &rd, uint64_t since, int32_t *by) const
{
	if (by)
		*by = Wanted::Routed::any;
	const Name &n = w.name;
	const bool made_by_step = n.kind != Kind::snapshot && n.kind != Kind::rows && n.kind != Kind::request && !in_storage(n);
	bool maker_there = false;	// a believed node is on a shard that makes it
	// x says it is not gone
	const auto not_gone = [&](int32_t x) {
		if (peers.ev.absent(x, now))
			return false;
		const Heard *h = peers.ev.answered(x, rd.lane, since);
		if (!h || h->told.admission != rd.told->admission)
			return true;	// it has not answered
		const Entry &e = peers.ev.seen.at(x);
		if (layout.is_requester(x))
			return holds(x, e, n, rd);
		if (graph.holds(e.self, h->rec, *rd.told, n))	// (by its answer, fresh or not)
			return true;
		if (h->rec.attempt != rd.told->attempt)
			return true;	// (it says nothing of this attempt yet)
		if (graph.to_make(x, e.self, h->rec, *rd.told, n))
			return true;
		maker_there = maker_there || (made_by_step && !e.self.role && graph.makes_on(graph.made_on(n), e.self.shard));
		return false;
	};
	if (any_candidate(w, rd, [&](int32_t x) {
		    if (!not_gone(x))
			    return false;
		    if (by)
			    *by = x;
		    return true;
	    }))
		return false;
	return !made_by_step || maker_there || !graph.after_start(n, *rd.told);
}

}	// namespace protocol
