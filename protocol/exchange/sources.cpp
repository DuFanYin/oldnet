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

// what it lacks of a lane's request, each name once: where it is first said (list_wants), with what is said there of who
// may hold it
std::vector<Want> Sources::wants(const Owner &o) const
{
	std::vector<Want> out = list_wants(o);
	std::set<Name> seen;
	std::erase_if(out, [&](const Want &w) { return !seen.insert(w.name).second; });
	return out;
}

// ... in the order it asks for them, a name as often as something takes it: need by need (needs)
std::vector<Want> Sources::list_wants(const Owner &o) const
{
	std::vector<Want> out;
	for (const Need &g : o.needs(here)) {
		const std::vector<Want> ws = routes(o, g);
		out.insert(out.end(), ws.begin(), ws.end());
	}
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
	case Of::round: want_round(o, out, g.round); break;
	case Of::value: want(o, out, g.name); break;
	case Of::log:
		if (!o.in_log(g.name)) {
			out.push_back(Want{ g.name });
			out.back().peer = true;
		}
		break;
	}
	for (Want &w : out)
		w.holds_up = g.holds_up;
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

// ... and at what is heard of node x: of its shard's nodes, for the KV cache to take; of the nodes that may give a part of its
// all-reduce or the sum (Graph::candidates: those of the stage whose parts they are, and of the stage that adds them;
// at the head's, those on the shards whose parts it gathers)
bool Sources::reads_node(const Need &g, int32_t x) const
{
	using Of = Need::Of;
	switch (g.of) {
	case Of::kv_cache: return graph.listed_on(x, here.shard);
	case Of::round:
		return graph.listed_of(x, g.round.stage) || graph.listed_of(x, graph.adding_stage(g.round.stage, g.round.round)) ||
		       std::any_of(g.round.gathered.begin(), g.round.gathered.end(), [&](const Name &p) { return graph.listed_on(x, p.at); });
	default: return false;
	}
}

// What a lane's run wants, kept (Wanted): laid out anew if the lane's own state or the process's is other than it was
// laid out by; else each group made anew that looks at a value whose being held changed, at one that began to come or
// comes no more, or at a node of which what is heard changed (heard: as it said, or by time alone). The same as wants
// gives, each time: with Settings::verify it is compared
const std::vector<Want> &Sources::wants_kept(const Owner &o, Wanted &w, bool anew, const std::vector<Name> &held, const std::vector<Name> &coming,
					     const std::vector<Peers::Changed> &heard) const
{
	const int lane = o.reading().lane;
	bool other = false;
	if (anew) {
		w.needs.clear();
		for (Need &n : o.needs(here))
			w.needs.emplace_back().need = std::move(n);
		other = true;
	} else
		for (Wanted::Routed &g : w.needs) {
			if (g.stale)
				continue;
			g.stale = std::any_of(held.begin(), held.end(), [&](const Name &n) { return reads_value(g.need, n); }) ||
				  std::any_of(coming.begin(), coming.end(), [&](const Name &n) { return reads_value(g.need, n); }) ||
				  std::any_of(heard.begin(), heard.end(), [&](const Peers::Changed &h) {
					  // (of the steps of an all-reduce, a record says by the step: Graph::steps_other)
					  return (h.lane < 0 || h.lane == lane) && reads_node(g.need, h.x) && (g.need.of != Need::Of::round || h.steps.has(g.need.step));
				  });
		}
	for (Wanted::Routed &g : w.needs)
		if (g.stale) {
			std::vector<Want> ws = routes(o, g.need);
			g.stale = false;
			if (ws != g.wants) {
				// what was judged of a want that stays stays with it (the wants keep their order: each looked for
				// past the last found)
				std::vector<Wanted::Routed::Judged> of(ws.size());
				size_t j = 0;
				for (size_t i = 0; i < ws.size() && j < g.wants.size(); i++)
					if (const size_t k = (size_t)(std::find(g.wants.begin() + (long)j, g.wants.end(), ws[i]) - g.wants.begin());
					    k < g.wants.size()) {
						if (k < g.of.size())
							of[i] = g.of[k];
						j = k + 1;
					}
				g.wants = std::move(ws);
				g.of = std::move(of);
				g.judged = false;
				other = true;
			}
		}
	w.same = !other;
	if (other) {
		w.all.clear();
		std::set<Name> seen;
		for (const Wanted::Routed &g : w.needs)
			for (const Want &x : g.wants)
				if (seen.insert(x.name).second)
					w.all.push_back(x);
	}
	if (verify && w.all != wants(o)) {
		net.log(std::format("node {}: lane {}: what it kept of what it wants is other than what it wants", id, lane));
		std::abort();
	}
	return w.all;
}

// (what it makes itself when asked, it asks of no one: a step's rows of the tables its own storage holds)
void Sources::want(const Owner &o, std::vector<Want> &out, const Name &n, int32_t hint) const
{
	if (!o.holds(n) && !o.makes_on_demand(n))
		out.push_back(Want{ n, hint });
}

// a node that answers gives n, by what it said of itself
bool Sources::giver_known(const Reading &rd, const Name &n) const
{
	for (int32_t x : graph.candidates(n))
		if (const Entry *e = x == id ? nullptr : peers.ev.answering_entry(x, now); e && gives(x, *e, n, rd).first)
			return true;
	return false;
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
void Sources::want_sum(const Owner &o, std::vector<Want> &out, const Name &sum, const std::vector<Name> &parts) const
{
	if (o.holds(sum))
		return;
	const Reading rd = o.reading();
	// each part it lacks: a node holds it; holds it or is to make it; holds it or is to make it soon
	bool held_all = true, promised_all = true, soon_all = true;
	for (const Name &n : parts)
		if (!o.holds(n)) {
			const bool g = giver_known(rd, n);
			// (one that gives it is as one to make it soon; with a part neither, what the rest are is never read)
			const int m = g ? 2 : promised_all ? maker_most(rd, n, soon_all ? 2 : 1) : 0;
			held_all = held_all && g;
			promised_all = promised_all && m >= 1;
			soon_all = soon_all && m >= 2;
		}
	const bool sum_held = giver_known(rd, sum);
	if (sum_held && (!soon_all || o.in.coming.count(sum))) {
		out.push_back(Want{ sum });
		return;
	}
	for (const Name &n : parts)
		want(o, out, n);
	// a part neither held nor to be made: the sum is looked for. Each part held or to come, and one only to come: both
	// ways stay open, the parts waited for and the sum asked of who holds it once that has lasted (lazy)
	if (!promised_all)
		out.push_back(Want{ sum });
	else if (!held_all)
		out.push_back(Want{ sum, -1, true });
}

// an all-reduce it takes part in: the sum or every other shard's part (in slices: want_slices). At the head's, its
// own part is its best and those of the shards it gathers, which are parts it takes too
void Sources::want_round(const Owner &o, std::vector<Want> &out, const Round &a) const
{
	if (o.holds(a.sum))
		return;
	if (o.sliced(a.stage, a.round, a.sum.step)) {
		want_slices(o, out, a);
		return;
	}
	std::vector<Name> parts;
	if (!a.gathered.empty() && !o.holds(part_name(a.sum.request, here.shard, a.round, a.sum.step)))
		parts = a.gathered;
	for (const Name &p : a.parts)
		if (p.at != here.shard)
			parts.push_back(p);
	want_sum(o, out, a.sum, parts);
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

// The node a value is taken of: one of its candidates xs that gives it by what it said of itself, a fact (gives). No
// node that is only to make it is among them, whatever it says: what a node will do is no reason to ask it before one
// that has the value, nor in place of looking for one (asks kept, below). Of several (Evidence::classified): last, the
// node it asked last; its counterpart by the layout (own); else by its place among its stage's nodes. -1: none known
int32_t Sources::giver(const Want &w, const std::vector<int32_t> &xs, int32_t last, const Reading &rd, int32_t own, uint32_t turn) const
{
	return peers.ev.classified(xs, rd.lane, now, [&](int32_t x, const Entry &e) { return gives(x, e, w.name, rd); }, last, turn, own).node;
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
	return r && graph.holds(e.self, *r, *rd.told, rd.retention, n);
}

Whom Sources::whom_anew(const Want &w, Asked &a, const Reading &rd, uint32_t turn) const
{
	Whom d;
	a.own = here.on_shard() ? graph.counterpart(w.name, here.shard, id) : -1;
	a.own = w.peer ? -1 : counterpart(w.name);	// (a log's value any node of the stage holds alike: no counterpart)
	a.peer = w.peer;
	a.xs = candidates(w, rd);
	d.x = giver(w, a.xs, a.to, rd, a.own, turn);
	d.taken = d.x >= 0;
	if (!d.taken)
		d.x = maker_to_ask(w, a.xs, a.to, rd, a.own, a.lacked_since, turn);
	d.with_maker = !d.taken && d.x >= 0;
	if (d.x < 0)
		d.x = peers.ev.next_in_turn(a.xs, now, turn, a.to, w.hint);
	return of_its_pieces(d, a);
}

// A piece of the value came of a node: it holds the value, a fact, whatever its record says, and what is missing of
// the value is asked of it while it answers, and no node is taken to give it by its record. A fact of the life it gave
// it in, as an answer of its is (Evidence::answered): heard in a later one, it is a candidate as any other
Whom Sources::of_its_pieces(Whom d, const Asked &a) const
{
	if (!d.taken && a.from >= 0 && a.from != id && peers.ev.answering_entry(a.from, now) && peers.ev.life_heard(a.from) == a.from_life)
		d = Whom{ a.from, true, false };
	return d;
}

// What each candidate is to the name is kept with its ask (Asked::Known) where its candidates are the layout's and the
// graph's alone: a step's values and the tables' rows, of a lane, with no node named as likely to hold it. (A
// snapshot's, a request's and a token's are also who said so, or a requester heard of: made each time.) Whom is taken
// of them is decided as of the evidence itself (Evidence::chosen, of what classified would ask it)
Whom Sources::whom(const Want &w, Asked &a, const Reading &rd, uint32_t turn, uint64_t asked_serial) const
{
	const Kind kind = w.name.kind;
	if (rd.lane < 0 || w.hint >= 0 || !(kind == Kind::handed || kind == Kind::part || kind == Kind::sum || kind == Kind::rows)) {
		a.known.clear();
		a.known_by = 0;
		return whom_anew(w, a, rd, turn);
	}
	const auto known = [&](int32_t x) {
		const Entry *e = peers.ev.answering_on(x, rd.lane, now);
		Asked::Known k{ x, peers.serial[(size_t)x], e != nullptr, !e && !peers.ev.quiet(x, now), { 0, 0 }, 0 };
		if (e) {
			k.gives = gives(x, *e, w.name, rd);
			k.maker = k.gives.first ? 0 : makes(x, *e, w.name, rd, true) ? 2 : makes(x, *e, w.name, rd) ? 1 : 0;	// (maker: what holds it makes it no more)
		}
		return k;
	};
	a.own = w.peer ? -1 : counterpart(w.name);
	if (a.known_by != asked_serial || a.peer != w.peer) {
		a.known_by = asked_serial;
		a.peer = w.peer;
		a.own = here.on_shard() ? graph.counterpart(w.name, here.shard, id) : -1;
		a.xs = candidates(w, rd);
		a.known.clear();
		for (int32_t x : a.xs)
			a.known.push_back(known(x));
	} else
		for (Asked::Known &k : a.known)
			if (k.serial != peers.serial[(size_t)k.x])
				k = known(k.x);
	Whom d;
	d.x = peers.ev.chosen(a.xs, [&](size_t i) { return a.known[i].answers ? a.known[i].gives : std::pair<int, int32_t>{ 0, 0 }; }, a.to, turn, a.own).node;
	d.taken = d.x >= 0;
	if (!d.taken && switches.asks_kept)	// (maker_to_ask)
		d.x = peers.ev.chosen(
				a.xs,
				[&](size_t i) -> std::pair<int, int32_t> {
					const Asked::Known &k = a.known[i];
					if (!k.answers)
						return { k.x == a.own && k.silent ? 2 : 0, 0 };
					int m = k.maker;
					if (m == 1 && k.x == a.own && switches.asked_once)
						if (const Heard *h = peers.ev.fresh_said(k.x, rd.lane, now); !h || h->echo < a.lacked_since)
							m = 2;
					return { m, 0 };
				},
				a.to, turn, a.own)
			      .node;
	d.with_maker = !d.taken && d.x >= 0;
	if (d.x < 0)
		d.x = peers.ev.next_in_turn(a.xs, now, turn, a.to, w.hint);
	d = of_its_pieces(d, a);
	if (verify) {
		Asked b = a;
		if (whom_anew(w, b, rd, turn) != d || b.xs != a.xs || b.own != a.own) {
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
// (giver sees none of it), and while an ask waits here the asker goes on looking for a holder, a candidate
// a poll period (Asking::ask). Without asks kept every ask is of a node that may hold the value now, each candidate in
// its turn, and a request is as right and only slower.

// node x makes a value, by its record (Graph::makes; soon: Graph::makes_soon)
// (one not told of the lane's admission yet works from the attempt's start: the ask tells it)
bool Sources::makes(int32_t x, const Entry &e, const Name &n, const Reading &rd, bool soon) const
{
	if (!layout.is_node(x))
		return false;
	const int K = rd.retention;
	auto by = [&](const LaneRecord &r, const Told &told) { return soon ? graph.makes_soon(x, e.self, r, told, K, n) : graph.makes(x, e.self, r, told, K, n); };
	if (n.kind == Kind::rows)	// made by the layout alone
		return by(at_start, Told{});
	const LaneRecord *r = rd.made_by(peers.ev, x, now);	// (of no lane: as one at a request's start)
	return r && by(*r, *rd.told);
}

// what node x is to a value it does not hold, by its record: to make it soon (2), or later (1); neither (0)
int Sources::maker(int32_t x, const Entry &e, const Name &n, const Reading &rd) const
{
	return holds(x, e, n, rd) ? 0 : makes(x, e, n, rd, true) ? 2 : makes(x, e, n, rd) ? 1 : 0;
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
int32_t Sources::maker_to_ask(const Want &w, const std::vector<int32_t> &xs, int32_t last, const Reading &rd, int32_t own, uint64_t since, uint32_t turn) const
{
	if (!switches.asks_kept)
		return -1;
	return peers.ev.classified(xs, rd.lane, now,
			     [&](int32_t x, const Entry &e) {
				     int k = maker(x, e, w.name, rd);
				     if (k == 1 && x == own && rd.lane >= 0 && switches.asked_once)
					     if (const Heard *h = peers.ev.fresh_said(x, e, rd.lane, now); !h || h->echo < since)
						     k = 2;
				     return std::pair<int, int32_t>{ k, 0 };
			     },
			     last, turn, own, 2)
		.node;
}

// What the nodes that answer are to n at most, by their records (maker): to make it soon (2), later (1), neither (0).
// An ask can wait at such a node. Looked at until one is `enough`; asks not kept, none (0)
int Sources::maker_most(const Reading &rd, const Name &n, int enough) const
{
	if (!switches.asks_kept)
		return 0;
	int most = 0;
	for (int32_t x : graph.candidates(n))
		if (const Entry *e = x == id ? nullptr : peers.ev.answering_entry(x, now))
			if ((most = std::max(most, maker(x, *e, n, rd))) >= enough)
				break;
	return most;
}

// The asker's counterpart by the layout is there and is to make the value soon, by what it said (as maker_to_ask takes
// it: what it said before the value was wanted says less than it has done). While it is, its forecast is gone by though
// another node holds the value: for a poll period from when one was first seen to (Asking::ask)
bool Sources::own_makes_soon(const Want &w, const Asked &a, const Reading &rd) const
{
	if (!switches.asks_kept || a.own < 0 || rd.lane < 0)
		return false;
	const Entry *e = peers.ev.answering_on(a.own, rd.lane, now);
	if (!e)
		return false;
	int k = maker(a.own, *e, w.name, rd);
	if (k == 1 && switches.asked_once)
		if (const Heard *h = peers.ev.fresh_said(a.own, *e, rd.lane, now); !h || h->echo < a.lacked_since)
			k = 2;
	return k == 2;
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
		if (graph.holds(e.self, h->rec, *rd.told, rd.retention, n))	// (by its answer, fresh or not)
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

// ---- all-reduces in slices

// All-reduces in slices (Terms::allreduce_slices, the group's): an all-reduce goes in slices where they end it sooner on a node's
// link up than the partial sums whole. Whole, a node gives its part to each of the stage's other shards (the handoff's:
// the next stage's) and adds theirs; in slices, a slice of it to each, and its slice of the sum, the own bytes first, to
// each other: a P-th of the bytes on each link. The same sum either way (protocol/base/reduce.h): without slices every
// all-reduce goes whole, and a step takes longer where the link up is what it waits for. Here, what a node asks for of
// such an all-reduce; what its step does with the slices is the run's (protocol/serving/run.cpp).

// what it lacks of an all-reduce in slices (r: its rank): the sum's slice r, or slice r of every other shard's part
// (want_sum); and the sum's other slices
void Sources::want_slices(const Owner &o, std::vector<Want> &out, const Round &a) const
{
	const int r = layout.rank(here.shard);
	std::vector<Name> parts;
	for (const Name &p : a.parts)
		if (p.at != here.shard)
			parts.push_back(slice_name(p, r));
	want_sum(o, out, slice_name(a.sum, r), parts);
	for (int k = 0; k < layout.P; k++)
		if (k != r)
			want(o, out, slice_name(a.sum, k));
}

}	// namespace protocol
