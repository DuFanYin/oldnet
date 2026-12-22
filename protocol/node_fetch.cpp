// What a node lacks, and takes of others by name: what, of whom, a window at a time, and the pieces as they come.
#include <algorithm>
#include <cstdlib>
#include <format>
#include <map>
#include <utility>

#include "protocol/node.h"

namespace protocol {

// ---- what it lacks

// what it lacks of a lane's request, each name once: where it is first said (list_wants), with what is said there of who
// may hold it
std::vector<Node::Want> Node::wants(const Lane &l) const
{
	std::vector<Want> out = list_wants(l);
	std::set<Name> seen;
	std::erase_if(out, [&](const Want &w) { return !seen.insert(w.name).second; });
	return out;
}

// ... in the order it asks for them, a name as often as something takes it: group by group (wanted_groups)
std::vector<Node::Want> Node::list_wants(const Lane &l) const
{
	std::vector<Want> out;
	for (const Wanted::Group &g : wanted_groups(l)) {
		const std::vector<Want> ws = group_wants(l, g);
		out.insert(out.end(), ws.begin(), ws.end());
	}
	return out;
}

// The groups of what a lane's run wants, in the order it asks for them, by the lane's own state and the process's
// (Wanted::Key says all of it that is read here and in group_wants)
std::vector<Node::Wanted::Group> Node::wanted_groups(const Lane &l) const
{
	using Of = Wanted::Group::Of;
	std::vector<Wanted::Group> out;
	const Run &run = *l.run;
	const Work &work = run.work;
	const Told &told = l.told;
	auto group = [&](Of of) -> Wanted::Group & {
		out.emplace_back().of = of;
		return out.back();
	};
	auto round = [&](int32_t i, const Round &a) {
		Wanted::Group &g = group(Of::round);
		g.step = i;
		g.round = a;
	};
	if (!run.req) {
		group(Of::request);
		return out;
	}
	group(Of::jobs);	// what it was asked to make: what it is made of
	group(Of::copies);	// the checkpoints of other shards it keeps (node_copies.cpp)
	if (!on_shard() || loaded_ != shard_)
		return out;
	const int g = stage();
	const int32_t lo = kept_after(told, l.terms.retention_steps);	// the values of steps up to here are kept no more
	group(Of::kv_cache);	// TakeStart, CatchUp
	if (work.cache == NONE)
		return out;
	// the all-reduces of the step it computes (Graph::recipe), the one it waits at and those ahead of it: each part is
	// given once it is made, and the handoff of the stage before was on its way before the step began
	if (work.step && work.step->i > lo)
		for (const Round &a : work.step->recipe.rounds)
			round(work.step->i, a);
	// what its next steps take of the stage before: what each begins with, the handoff that stage ends it with, its rows
	for (int32_t i = work.cache + 1; i <= work.cache + steps_asked_ahead && i < run.steps.L() && i <= told.watermark + l.terms.steps_in_flight; i++) {
		if (i <= lo || (work.step && work.step->i >= i))
			continue;
		const Recipe r = recipe(l, i);
		if (r.input)
			group(Of::value).name = *r.input;
		for (const Round &a : r.rounds)
			if (a.stage != g)
				round(i, a);
		if (r.rows)
			group(Of::value).name = *r.rows;
	}
	return out;
}

// what a group wants, as things are: by which values are held and which are coming (reads_value says which names it
// looks at), and by what is heard of the nodes that may give them (reads_node)
std::vector<Node::Want> Node::group_wants(const Lane &l, const Wanted::Group &g) const
{
	using Of = Wanted::Group::Of;
	std::vector<Want> out;
	const Run &run = *l.run;
	const RequestId &request = l.told.request();
	switch (g.of) {
	case Of::request: want(l, out, request_name(request)); break;
	case Of::jobs:
		for (const auto &[n, s] : run.out.jobs) {	// likely of who asked
			if (s.making)
				continue;
			if (n.kind == Kind::part)
				want(l, out, handed_name(request, graph.LAST(), n.step), s.from);
			else if (n.kind == Kind::rows) {
				std::vector<int32_t> tokens, missing;
				rows_tokens(l, n.at, n.step, tokens, &missing);
				for (int32_t j : missing)
					want(l, out, token_name(request, j), s.from);
			}
		}
		break;
	case Of::copies: want_copies(l, out); break;
	case Of::kv_cache:
		if (const KvCacheChoice t = kv_cache_to_take(l); t.current)
			out.push_back(Want{ packed_name(request, shard_, NONE, -1) });
		else if (t.step >= 0 && !snapshot_held(l, shard_, t.step) && !stores(l, shard_, t.step))
			out.push_back(Want{ snapshot_name(request, shard_, t.step, -1) });
		break;
	case Of::round: want_round(l, out, g.round); break;
	case Of::value: want(l, out, g.name); break;
	}
	return out;
}

// a group looks at whether n is held, or coming: the request; the tokens and what the last stage hands on, of which
// its jobs are made; the snapshots; the parts and the sums of its all-reduce, and their slices; its one value
bool Node::reads_value(const Wanted::Group &g, const Name &n) const
{
	using Of = Wanted::Group::Of;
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
	case Of::value: return n == g.name;
	}
	return true;
}

// ... and at what is heard of node x: of its shard's nodes, to catch up; of the nodes that may give a part of its
// all-reduce or the sum (Graph::candidates: those of the stage whose parts they are, and of the stage that adds them;
// at the head's, those on the shards whose parts it gathers)
bool Node::reads_node(const Wanted::Group &g, int32_t x) const
{
	using Of = Wanted::Group::Of;
	switch (g.of) {
	case Of::kv_cache: return graph.listed_on(x, shard_);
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
const std::vector<Node::Want> &Node::wants_kept(Lane &l, const std::vector<HeardChanged> &heard)
{
	Run &run = *l.run;
	Wanted &w = run.wanted;
	const Wanted::Key key{ run.req.has_value(), shard_, loaded_, role_.has_value(), l.told, run.work.cache, run.work.step ? run.work.step->i : NONE,
			       run.out.jobs_changed, stored_changed, placed };
	const std::vector<Name> &held = run.held_changed;
	const std::vector<Name> coming = std::exchange(run.in.noted, {});
	bool other = false;
	if (!w.key || *w.key != key) {
		w.key = key;
		w.groups = wanted_groups(l);
		other = true;
	} else
		for (Wanted::Group &g : w.groups) {
			if (g.stale)
				continue;
			g.stale = std::any_of(held.begin(), held.end(), [&](const Name &n) { return reads_value(g, n); }) ||
				  std::any_of(coming.begin(), coming.end(), [&](const Name &n) { return reads_value(g, n); }) ||
				  std::any_of(heard.begin(), heard.end(), [&](const HeardChanged &h) {
					  // (of the steps of an all-reduce, a record says by the step: Graph::steps_other)
					  return (h.lane < 0 || h.lane == l.k) && reads_node(g, h.x) && (g.of != Wanted::Group::Of::round || h.steps.has(g.step));
				  });
		}
	for (Wanted::Group &g : w.groups)
		if (g.stale) {
			std::vector<Want> ws = group_wants(l, g);
			g.stale = false;
			if (ws != g.wants) {
				g.wants = std::move(ws);
				other = true;
			}
		}
	w.same = !other;
	if (other) {
		w.all.clear();
		std::set<Name> seen;
		for (const Wanted::Group &g : w.groups)
			for (const Want &x : g.wants)
				if (seen.insert(x.name).second)
					w.all.push_back(x);
	}
	if (verify && w.all != wants(l)) {
		net.log(std::format("node {}: lane {}: what it kept of what it wants is other than what it wants", id, l.k));
		std::abort();
	}
	return w.all;
}

void Node::want(const Lane &l, std::vector<Want> &out, const Name &n, int32_t hint) const
{
	if (!held(l, n))
		out.push_back(Want{ n, hint });
}

// a node that answers gives n, by what it said of itself
bool Node::giver_known(const Lane &l, const Name &n) const
{
	for (int32_t x : graph.candidates(n))
		if (const Entry *e = x == id ? nullptr : ev.answering_entry(x, now); e && gives(x, *e, n, &l).first)
			return true;
	return false;
}

// A sum (or a sum's slice) it lacks comes two ways: of a node that holds it, or made here of its parts. Either way it is
// taken of nodes that hold what is asked, a fact; a part that is only to be made is no reason to leave the sum where it
// is held. Its parts, while each it lacks is held by a node that answers (the layout's way: each of its counterpart), so
// that the parts on their way are not left for the sum as the first node of the stage is past the all-reduce. With a
// part no node is known to hold (one past the step keeps no part but the handoff's): the sum alone, of a node known to
// hold it; the sum held says that part was made already, by another. The sum that has begun to come stays while it is
// held there. With no node known to hold the sum: the parts (each may be asked of a node that is to make it:
// node_subscribe.cpp); and with a part neither held nor to be made by a node known, the sum too, asked of its
// candidates in turn: one of them may hold it
void Node::want_sum(const Lane &l, std::vector<Want> &out, const Name &sum, const std::vector<Name> &parts) const
{
	if (held(l, sum))
		return;
	bool held_all = true, promised_all = true;	// each part it lacks: a node holds it; holds it or is to make it
	for (const Name &n : parts)
		if (!held(l, n)) {
			const bool g = giver_known(l, n);
			held_all = held_all && g;
			promised_all = promised_all && (g || maker_known(l, n));
		}
	if (giver_known(l, sum) && (!held_all || l.run->in.coming.count(sum))) {
		out.push_back(Want{ sum });
		return;
	}
	for (const Name &n : parts)
		want(l, out, n);
	if (!promised_all)
		out.push_back(Want{ sum });
}

// an all-reduce it takes part in: the sum or every other shard's part (in slices: node_slices.cpp). At the head's, its
// own part is its best and those of the shards it gathers, which are parts it takes too
void Node::want_round(const Lane &l, std::vector<Want> &out, const Round &a) const
{
	if (held(l, a.sum))
		return;
	if (sliced(l, a.stage, a.round, a.sum.step)) {
		want_slices(l, out, a);
		return;
	}
	std::vector<Name> parts;
	if (!a.gathered.empty() && !held(l, part_name(a.sum.request, shard_, a.round, a.sum.step)))
		parts = a.gathered;
	for (const Name &p : a.parts)
		if (p.at != shard_)
			parts.push_back(p);
	want_sum(l, out, a.sum, parts);
}

// its shard's weights, two ranges at a time
std::vector<Node::Want> Node::weights_wanted() const
{
	std::vector<Want> out;
	for (int32_t r = 0; pulled && r < pulled->ranges && out.size() < 2; r++)
		if (!pulled->written.count(r) && !pulled->writing.count(r))
			out.push_back(Want{ weights_name(pulled->q, r) });
	return out;
}

// ---- of whom

// The nodes a value is asked of: its candidates by the layout; of a checkpoint, the nodes on its shard and those whose
// record says their storage holds it; of the request, any node that said it has it (once had, it has it: what it said
// first will do); and the hint. But itself, and a requester not heard yet (its address comes with what it sends)
std::vector<int32_t> Node::candidates(const Want &w, const Lane *l) const
{
	const Name &n = w.name;
	std::vector<int32_t> xs;
	if (n.kind == Kind::snapshot) {
		xs = graph.nodes_on(n.at);
		if (n.round != packed_round && l)
			for (const auto &[x, e] : ev.seen)
				if (const LaneRecord *r = layout.is_node(x) ? fresh_record(x, *l) : nullptr;
				    r && std::find(r->stored.begin(), r->stored.end(), std::pair<int32_t, int32_t>{ n.at, n.step }) != r->stored.end())
					xs.push_back(x);
	} else {
		xs = graph.candidates(n).list();
		if (n.kind == Kind::request && l)
			for (const auto &[x, e] : ev.seen)
				if (layout.is_node(x) && (int)e.said.size() > l->k && e.said[(size_t)l->k].told.admission == l->told.admission && e.said[(size_t)l->k].rec.prompt)
					xs.push_back(x);
	}
	if (w.hint >= 0)
		xs.push_back(w.hint);
	std::vector<int32_t> out;
	for (int32_t x : xs)
		if (x >= 0 && x != id && (layout.is_node(x) || ev.heard_of(x)) && std::find(out.begin(), out.end(), x) == out.end())
			out.push_back(x);
	return out;
}

// The node a value is taken of: one of its candidates xs that gives it by what it said of itself, a fact (gives). No
// node that is only to make it is among them, whatever it says: what a node will do is no reason to ask it before one
// that has the value, nor in place of looking for one (node_subscribe.cpp). Of several (Evidence::classified): last, the
// node it asked last; its counterpart by the layout (own); else by its place among its stage's nodes. -1: none known
int32_t Node::giver(const Want &w, const std::vector<int32_t> &xs, int32_t last, const Lane *l, int32_t own) const
{
	return ev.classified(xs, l ? l->k : -1, now, [&](int32_t x, const Entry &e) { return gives(x, e, w.name, l); }, last, place(), own).node;
}

// its place among the nodes of its stage as Graph::nodes_of_stage lists them: its shard's rank, then its place on the
// shard; off a shard, its id. The askers whose counterpart does not give (it is absent, or makes the value no more) are
// spread by it over the nodes that do (by their ids they would not be: a shard's nodes' ids are alike modulo the
// shards)
uint32_t Node::place() const
{
	if (shard_ < 0)
		return (uint32_t)id;
	const std::vector<int32_t> &ns = graph.nodes_of_stage(layout.stage(shard_));
	return (uint32_t)(std::find(ns.begin(), ns.end(), id) - ns.begin());
}

// Whether node x gives a value by its record, and its rank among those that do ({ 0, 0 }: it does not): it holds it.
// Those alike are asked by the asker's place (Evidence::classified), whatever their records say of how far each is. But
// its shard's KV cache as it is, of a node more than a step past its own: one that can be spared first (packing it holds
// no one up), then the farthest on by what it said (it is at least there: any of them will do, and one node gives it)
std::pair<int, int32_t> Node::gives(int32_t x, const Entry &e, const Name &n, const Lane *l) const
{
	if (!holds(x, e, n, l))
		return { 0, 0 };
	if (n.kind != Kind::snapshot || n.round != packed_round)
		return { 1, 0 };
	const LaneRecord *r = l && layout.is_node(x) ? fresh_record(x, *l) : nullptr;
	const int32_t mine = l->run->work.cache;
	if (!r || (mine != NONE && r->cache <= mine + 1))
		return { 0, 0 };
	return { 1, (e.self.spare ? 1 << 30 : 0) + r->cache };
}

bool Node::holds(int32_t x, const Entry &e, const Name &n, const Lane *l) const
{
	if (layout.is_requester(x)) {
		const Told *t = e.said.empty() ? nullptr : &e.said.front().told;
		return t && t->request() == n.request && (n.kind == Kind::request || (n.kind == Kind::token && n.step < t->collected));
	}
	Name m = n;
	if (m.kind == Kind::snapshot)
		m.by = x;	// as x has it
	if (!l)
		return graph.holds(x, e.self, at_start, Told{}, terms.request.retention_steps, m);
	const Heard *h = ev.fresh_said(x, e, l->k, now);
	return h && h->told.admission == l->told.admission && graph.holds(x, e.self, h->rec, l->told, l->terms.retention_steps, m);
}

// ---- asked, and taken

// what it lacks: its shard's weights, each lane's values, the request the coordinator takes in; the asks to a node go
// together
void Node::ask()
{
	std::map<int32_t, Datagram> out;
	ask_for(weights_in, weights_wanted(), nullptr, out);
	// a list short enough to be told from the one before by looking: that
	auto listed = [](const Fetch &f, const std::vector<Want> &ws) {
		return std::equal(ws.begin(), ws.end(), f.listed.begin(), f.listed.end(), [](const Want &w, const Name &n) { return w.name == n; });
	};
	const std::vector<Want> weights = weights_wanted();
	ask_for(weights_in, weights, listed(weights_in, weights), nullptr, o);
	// the nodes of which what is heard is other than when it last settled: as they said, or by time alone
	std::vector<HeardChanged> heard = std::exchange(heard_changed, {});
	for (int32_t x : ev.turned(now))
		heard.push_back(HeardChanged{ x });
	for (const HeardChanged &h : heard)
		if (layout.is_node(h.x))
			heard_serial[(size_t)h.x]++;
	for (Lane &l : lanes_)
			ask_for(l.run->in, wants(l), &l, out);
		ask_for(role_->intake->fetch, { Want{ request_name(role_->intake->request) } }, nullptr, out);
	for (auto &[x, d] : out)
		send(x, std::move(d));
		if (l.run) {
			if (const Run::AskedBy by{ l.told, shard_, role_.has_value(), placed }; l.run->asked_by != by) {
				l.run->asked_by = by;
				l.run->asked_serial++;
			}
			const std::vector<Want> &ws = wants_kept(l, heard);
			ask_for(l.run->in, ws, l.run->wanted.same, &l, o);
		}
	if (role_ && role_->intake && !role_->intake->values.get(request_name(role_->intake->request))) {
		const std::vector<Want> request{ Want{ request_name(role_->intake->request) } };
		ask_for(role_->intake->fetch, request, listed(role_->intake->fetch, request), nullptr, o);
	}
	ask_waiting(o);
namespace {

// the name as it is asked of node x: a snapshot's, that node's (a node's packing is its own)
Name asked_of(Name n, int32_t x)
{
	if (n.kind == Kind::snapshot)
		n.by = x;
	return n;
}

}	// namespace

// Asked once: what else waits at a maker an ask is said to goes with it. That datagram names every ask waiting at the
// node: once the node echoes it, it has them all (Evidence::told_asks). What waits at a node is every ask left with it
// (said) but those said this time by their windows; they go in the order they were asked for
void Node::ask_waiting(AsksOut &o)
{
	std::set<int32_t> makers;
	for (const auto &[x, a] : o.said)
		makers.insert(x);
	if (makers.empty())
		return;
	struct Waiting {
		Name name;	// as it is asked of that node
		Asked *asked;
		Fetch *fetch;
		int lane;
	};
	std::map<int32_t, std::vector<Waiting>> waits;
	for (const AsksOut::Asking &g : o.asking) {
		std::vector<Asked *> as;
		for (auto &[n, a] : g.fetch->asked)
			if (a.said != 0 && makers.count(a.to) && !o.windows.count(&a))
				as.push_back(&a);
		std::sort(as.begin(), as.end(), [](const Asked *a, const Asked *b) { return a->place() < b->place(); });
		for (Asked *a : as)
			waits[a->to].push_back({ asked_of(g.fetch->listed[a->place()], a->to), a, g.fetch, g.lane });
	}
	for (const auto &[x, ws] : waits)
		for (const Waiting &w : ws) {
			ask_datagram(o, x, w.lane).asks.push_back(Ask{ w.name, w.asked->off, w.asked->len });
			w.fetch->asked_at(*w.asked, now);
		}
}

}

namespace {

// the name a piece's value is asked by: a snapshot's, of any node's; one packed of a KV cache as it is, of no step
Name asked_as(Name n)
{
	if (n.kind == Kind::snapshot) {
		n.by = -1;
		if (n.round == packed_round)
			n.step = NONE;
	}
	return n;
}

}	// namespace

Node::Whom Node::whom_anew(const Want &w, Asked &a, const Lane *l, uint32_t turn) const
{
	Whom d;
	a.own = on_shard() ? graph.counterpart(w.name, shard_, id) : -1;
	a.xs = candidates(w, l);
	d.x = giver(w, a.xs, a.to, l, a.own);
	d.taken = d.x >= 0;
	if (!d.taken)
		d.x = maker_to_ask(w, a.xs, a.to, l, a.own, a.lacked_since);
	d.with_maker = !d.taken && d.x >= 0;
	if (d.x < 0)
		d.x = ev.next_in_turn(a.xs, now, turn, a.to, w.hint);
	return d;
}

// What each candidate is to the name is kept with its ask (Asked::Known) where its candidates are the layout's and the
// graph's alone: a step's values and the tables' rows, of a lane, with no node named as likely to hold it. (A
// snapshot's, a request's and a token's are also who said so, or a requester heard of: made each time.) Whom is taken
// of them is decided as of the evidence itself (Evidence::chosen, of what classified would ask it)
Node::Whom Node::whom(const Want &w, Asked &a, const Lane *l, uint32_t turn) const
{
	const Kind kind = w.name.kind;
	if (!l || w.hint >= 0 || !(kind == Kind::handed || kind == Kind::part || kind == Kind::sum || kind == Kind::rows)) {
		a.known.clear();
		a.known_by = 0;
		return whom_anew(w, a, l, turn);
	}
	const auto known = [&](int32_t x) {
		const Entry *e = ev.answering_on(x, l->k, now);
		Asked::Known k{ x, heard_serial[(size_t)x], e != nullptr, !e && !ev.quiet(x, now), { 0, 0 }, 0 };
		if (e) {
			k.gives = gives(x, *e, w.name, l);
			k.maker = k.gives.first ? 0 : makes(x, *e, w.name, l, true) ? 2 : makes(x, *e, w.name, l) ? 1 : 0;	// (maker: what holds it makes it no more)
		}
		return k;
	};
	if (a.known_by != l->run->asked_serial) {
		a.known_by = l->run->asked_serial;
		a.own = on_shard() ? graph.counterpart(w.name, shard_, id) : -1;
		a.xs = candidates(w, l);
		a.known.clear();
		for (int32_t x : a.xs)
			a.known.push_back(known(x));
	} else
		for (Asked::Known &k : a.known)
			if (k.serial != heard_serial[(size_t)k.x])
				k = known(k.x);
	Whom d;
	d.x = ev.chosen(a.xs, [&](size_t i) { return a.known[i].answers ? a.known[i].gives : std::pair<int, int32_t>{ 0, 0 }; }, a.to, turn, a.own).node;
	d.taken = d.x >= 0;
	if (!d.taken && switches.asks_kept)	// (maker_to_ask)
		d.x = ev.chosen(
				a.xs,
				[&](size_t i) -> std::pair<int, int32_t> {
					const Asked::Known &k = a.known[i];
					if (!k.answers)
						return { k.x == a.own && k.silent ? 2 : 0, 0 };
					int m = k.maker;
					if (m == 1 && k.x == a.own && switches.asked_once)
						if (const Heard *h = ev.fresh_said(k.x, l->k, now); !h || h->echo < a.lacked_since)
							m = 2;
					return { m, 0 };
				},
				a.to, turn, a.own)
			      .node;
	d.with_maker = !d.taken && d.x >= 0;
	if (d.x < 0)
		d.x = ev.next_in_turn(a.xs, now, turn, a.to, w.hint);
	if (verify) {
		Asked b = a;
		if (whom_anew(w, b, l, turn) != d || b.xs != a.xs || b.own != a.own) {
			net.log(std::format("node {}: lane {}: what it kept of the candidates of {} is other than what is heard of them", id, l->k, w.name.str()));
			std::abort();
		}
	}
	return d;
}

	if (!switches.asked_once)
	const uint64_t late = now + times.ask_again(terms.link);
// Each value it lacks and has not asked for lately, of one node. Taken: of a node that gives it (giver), each time, what
// it gives lost. With none known it is looked for: each time another candidate in its turn (Evidence::next_to_ask), which
// gives it if it holds it; one that answered it has not is asked again at its next turn, the value made meanwhile or not. Where asks are kept (node_subscribe.cpp) the ask goes first to a node that is to make the
// value and answers once it has it; the looking goes on all the same, slower: the value lacked for a poll period, each
// period another candidate is asked of itself with no name (it may hold the value by now; an ask with the name would
// wait there and be given twice). So a node that holds the value is asked within a bound whatever is expected of the
// others, and one found is asked from then on. What comes in pieces is kept only of a value still asked
void Node::ask_for(Fetch &f, const std::vector<Want> &ws, const Lane *l, std::map<int32_t, Datagram> &out)
//
// A name is looked at when it is to be asked (Fetch::due), not each time: between, its ask stands as it was left
void Node::ask_for(Fetch &f, const std::vector<Want> &ws, bool same, const Lane *l, AsksOut &o)
{
	if (!same || f.relist) {
		std::vector<Name> names;
		for (const Want &w : ws)
			names.push_back(w.name);
		f.list(std::move(names));
	}
	auto datagram_to = [&](int32_t x) -> Datagram & {
		auto [it, first] = out.try_emplace(x);
		if (first || header_size(it->second) + ask_bytes > datagram_bytes) {
			if (!first)
				send(x, std::move(it->second));
			it->second = head_to(x, l ? l->k : -1, header_most);
			it->second.asking = true;
		}
		return it->second;
	o.asking.push_back({ &f, lane });
	// (asked again as long after of whichever node: a link's condition is its profile's, Evidence::link)
	const uint64_t again = times.ask_again(terms.link);
	const std::vector<Asked *> due = f.due(now, again);
	if (verify) {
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
			net.log(std::format("node {}: lane {}: what it kept of what it asks for is other than what it wants", id, lane));
			std::abort();
		}
	}
	const uint32_t turn = due.empty() ? 0 : place();
	for (Asked *due_now : due) {
		Asked &a = *due_now;
		const Want &w = ws[a.place()];
		if (a.lacked_since == 0)
			a.lacked_since = now;
		if (a.at != 0 && now - a.at < ms_ns(set.ask_again_ms))
			x = maker_to_ask(w, xs, a.to, l, own);
			x = ev.next_to_ask(xs, now, place(), w.hint, ev.ask_again);
		const Whom d = whom(w, a, l, turn);
		const int32_t own = a.own, x = d.x;
		const std::vector<int32_t> &xs = a.xs;
		const bool taken = d.taken;	// of a node that gives it
		const bool with_maker = d.with_maker;	// its ask is left with a node that is to make it
		f.asked_at(a, now);	// asked; or no one to ask now: looked at again a while after
		if (x < 0)
			continue;
		// its counterpart, while another is asked (it did not answer) and it says nothing of the lane: asked about
		// itself when it is time, so that once it is heard again the next value is asked of it
		if (own >= 0 && own != x && ev.ask_due(own, now) && !(ev.answering_entry(own, now) && (!l || ev.fresh_said(own, l->k, now))))
			datagram_to(own);
			if (taken || now - std::max(a.lacked_since, a.probed_at) < times.poll)
			if (const int32_t o = ev.next_due(others, now, turn); o >= 0)
		// a snapshot comes of one node: its pieces of another go (a node's packing is its own)
		Name name = w.name;
		auto slot = f.coming.find(name);
		if (name.kind == Kind::snapshot) {
			name.by = x;
			f.comes_no_more([&](const auto &kv) { return kv.first.by != x && asked_as(kv.first) == w.name; });
			slot = std::find_if(f.coming.begin(), f.coming.end(), [&](const auto &kv) { return asked_as(kv.first) == w.name; });
			if (slot != f.coming.end())
				name = slot->first;	// packed as its KV cache was: of the step it came with
		}
		if (a.said != 0 && slot == f.coming.end() && heard >= a.said && heard + times.poll > now && !(a.late_at != 0 && now >= a.late_at) &&
			look_on();	// (it goes with what else waits at x, should an ask be said to x this time: ask_waiting)
		// the window from the first piece missing; of it, the pieces missing only (those that came after a lost one stay)
		const uint32_t window = times.window(ev.link(x));
		uint32_t off = 0;
		std::vector<Ask> gaps;
		if (slot != f.coming.end()) {
			const std::vector<bool> &h = slot->second.have;
			size_t k = (size_t)(std::find(h.begin(), h.end(), false) - h.begin());
			off = (uint32_t)k * piece_bytes;
			const size_t end = std::min(h.size(), ((size_t)off + window + piece_bytes - 1) / piece_bytes);
			while (k < end && gaps.size() < 16) {
				size_t e = k;
				while (e < end && !h[e])
					e++;
				gaps.push_back(Ask{ name, (uint32_t)k * piece_bytes, (uint32_t)(e - k) * piece_bytes });
				for (k = e; k < end && h[k]; k++) {
				}
			}
		}
		if (gaps.empty())
			gaps.push_back(Ask{ name, off, window });
		a.to = x;
		a.off = off;
		a.len = window;
		o.windows.insert(&a);
		if (with_maker && switches.asked_once && slot == f.coming.end())
		for (const Ask &g : gaps)
			datagram_to(x).asks.push_back(g);
		if (taken || now - std::max(a.lacked_since, a.probed_at) < ms_ns(set.poll_ms))
			continue;
		a.probed_at = now;
		std::vector<int32_t> others = xs;
		std::erase(others, x);
		if (const int32_t o = ev.next_to_ask(others, now, place(), -1, ev.poll); o >= 0)
			datagram_to(o);
	}
}

// a piece of a value asked for: the whole value, once every piece came. A snapshot's, of the node it is asked of: one
// packed anew (of another step) takes the place of the one that was coming
bool Node::Fetch::take(const Piece &p, uint64_t now, std::optional<std::vector<char>> &whole)
{
	auto a = asked.find(asked_as(p.name));
	if (a == asked.end() || p.off % piece_bytes != 0 || (p.total > 0 && p.off >= p.total) || (p.parity && !parity_fits(p)))
		return false;
	if (p.name.kind == Kind::snapshot) {
		if (p.name.by != a->second.to)
			return false;
		comes_no_more([&](const auto &kv) { return kv.first != p.name && asked_as(kv.first) == a->first; });
	}
	const uint32_t pieces = p.total == 0 ? 1 : (p.total + piece_bytes - 1) / piece_bytes;
	Slot &s = comes(p.name);
	if (s.have.empty() || s.total != p.total)
		s = Slot{ p.total, std::vector<char>(p.total), std::vector<bool>(pieces), pieces, std::nullopt };
	// how many pieces of a parity's run are missing; k: the last of them
	auto missing_of = [&](const Piece &parity, uint32_t &k) {
		uint32_t m = 0;
		for (uint32_t i = parity.off / piece_bytes, end = i + parity.parity; i < end; i++)
			if (!s.have[i]) {
				m++;
				k = i;
			}
		return m;
	};
	uint32_t k = p.off / piece_bytes;
	std::vector<char> made;
	const std::vector<char> *bytes = &p.bytes;
	if (p.parity) {
		const uint32_t m = missing_of(p, k);
		if (m == 0)
			return false;
		if (m > 1) {
			s.parity = p;
			return true;
		}
		made = restored(p, s.bytes, k);
		bytes = &made;
	} else if (p.bytes.size() != std::min(piece_bytes, p.total - p.off) || s.have[k])
		return false;
	for (;;) {	// the piece; and with it, what the parity kept is all but one of: that one too
		std::copy(bytes->begin(), bytes->end(), s.bytes.begin() + (size_t)k * piece_bytes);
		s.have[k] = true;
		s.missing--;
		if (!s.parity || missing_of(*s.parity, k) > 1)
			break;
		const Piece parity = std::move(*s.parity);
		s.parity.reset();
		if (s.have[k])	// none of its run is missing
			break;
		made = restored(parity, s.bytes, k);
		bytes = &made;
	}
	if (s.missing == 0) {
		whole = std::move(s.bytes);
		coming.erase(p.name);
		if (notes)
			noted.push_back(p.name);
		by_when.erase(a->second.turn);
		asked.erase(a);
		relist = true;
		return true;
	}
	asked_at(a->second, now);	// it comes: asked again only once none has come for a while
	// the window asked came half: the rest and as much again asked at once (what is on its way is not given again)
	const uint32_t from = a->second.off / piece_bytes;
	const uint32_t to = std::min<uint32_t>(pieces, (uint32_t)(((uint64_t)a->second.off + a->second.len + piece_bytes - 1) / piece_bytes));
	if (std::all_of(s.have.begin() + from, s.have.begin() + std::max(from, from + (to - std::min(from, to) + 1) / 2), [](bool h) { return h; }))
		asked_at(a->second, 0);
	return true;
}

void Node::Fetch::list(std::vector<Name> names)
{
	listed = std::move(names);
	relist = false;
	std::vector<Name> wanted = listed;
	std::sort(wanted.begin(), wanted.end());
	std::erase_if(asked, [&](auto &kv) {
		const bool goes = !std::binary_search(wanted.begin(), wanted.end(), kv.first);
		if (goes)
			by_when.erase(kv.second.turn);
		return goes;
	});
	comes_no_more([&](const auto &kv) { return !asked.count(asked_as(kv.first)); });
	for (uint32_t i = 0; i < listed.size(); i++) {
		const auto [it, anew] = asked.try_emplace(listed[i]);
		Asked &a = it->second;
		if (anew)
			a.turn = by_when.insert(by_when.begin(), &a);
		a.place_ = i;
	}
}

std::vector<Node::Asked *> Node::Fetch::due(uint64_t now, uint64_t again) const
{
	std::vector<Asked *> as;
	for (Asked *a : by_when) {
		if (a->at_ != 0 && now - a->at_ < again)
			break;
		as.push_back(a);
	}
	std::sort(as.begin(), as.end(), [](const Asked *a, const Asked *b) { return a->place_ < b->place_; });
	return as;
}

// a piece goes to who lacks its value, by its name: the shard it pulls, a lane whose request it is of, the request the
// coordinator takes in; one of a request in no lane here goes nowhere
void Node::take(const Piece &p)
{
	counts_.pieces_in++;
	bool taken = false;
	std::optional<std::vector<char>> whole;
	if (!p.name.request) {
		taken = weights_in.take(p, now, whole);
		taken = weights_in.take(p, now, whole, switches.last_window_once);
		if (whole)
			put_weights(p.name, std::move(*whole));
	}
	for (Lane &l : lanes_)
		if (p.name.request && l.run && l.told.request() == p.name.request && !held(l, p.name)) {
			whole.reset();
			taken = l.run->in.take(p, now, whole) || taken;
			taken = l.run->in.take(p, now, whole, switches.last_window_once) || taken;
			if (whole)
				put(l, p.name, std::move(*whole));
		}
	if (role_ && role_->intake && role_->intake->request == p.name.request) {
		whole.reset();
		taken = role_->intake->fetch.take(p, now, whole) || taken;
		taken = role_->intake->fetch.take(p, now, whole, switches.last_window_once) || taken;
		if (whole && !whole->empty())	// (an empty one is none: it is asked for again)
			role_->intake->values.put(request_name(role_->intake->request), std::move(*whole), Values::Kept::run);
	}
	counts_.pieces_unused += !taken;
}

uint64_t Node::Fetch::held_bytes() const
{
	uint64_t b = 0;
	for (const auto &[n, c] : coming)
		b += c.bytes.size() + (c.parity ? c.parity->bytes.size() : 0);
	return b;
}

}	// namespace protocol
