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

// ... in the order it asks for them, a name as often as something takes it: need by need (needs)
std::vector<Node::Want> Node::list_wants(const Lane &l) const
{
	std::vector<Want> out;
	for (const Need &g : needs(l)) {
		const std::vector<Want> ws = routes(l, g);
		out.insert(out.end(), ws.begin(), ws.end());
	}
	return out;
}

// the names a need is asked by, as things are: by which values are held and which are coming (reads_value says which names it
// looks at), and by what is heard of the nodes that may give them (reads_node)
std::vector<Node::Want> Node::routes(const Lane &l, const Need &g) const
{
	using Of = Need::Of;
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
			out.push_back(Want{ packed_name(request, res.shard, NONE, -1) });
		else if (t.step >= 0 && !snapshot_held(l, res.shard, t.step) && !stores(l, res.shard, t.step))
			out.push_back(Want{ snapshot_name(request, res.shard, t.step, -1) });
		break;
	case Of::round: want_round(l, out, g.round); break;
	case Of::value: want(l, out, g.name); break;
	}
	for (Want &w : out)
		w.holds_up = g.holds_up;
	return out;
}

// a group looks at whether n is held, or coming: the request; the tokens and what the last stage hands on, of which
// its jobs are made; the snapshots; the parts and the sums of its all-reduce, and their slices; its one value
bool Node::reads_value(const Need &g, const Name &n) const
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
	case Of::value: return n == g.name;
	}
	return true;
}

// ... and at what is heard of node x: of its shard's nodes, to catch up; of the nodes that may give a part of its
// all-reduce or the sum (Graph::candidates: those of the stage whose parts they are, and of the stage that adds them;
// at the head's, those on the shards whose parts it gathers)
bool Node::reads_node(const Need &g, int32_t x) const
{
	using Of = Need::Of;
	switch (g.of) {
	case Of::kv_cache: return graph.listed_on(x, res.shard);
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
const std::vector<Node::Want> &Node::wants_kept(Lane &l, const std::vector<Peers::Changed> &heard)
{
	Run &run = *l.run;
	Wanted &w = run.wanted;
	const Wanted::Key key{ run.req.has_value(), res.shard, res.loaded, role_.has_value(), l.told, run.work.kv.cache, run.work.kv.step ? run.work.kv.step->i : NONE,
			       run.work.kv.step ? run.work.kv.step->waiting : -1, run.out.jobs_changed, run.cps.changes(), peers.placed };
	const std::vector<Name> &held = run.held_changed;
	const std::vector<Name> coming = std::exchange(run.in.noted, {});
	bool other = false;
	if (!w.key || *w.key != key) {
		w.key = key;
		w.needs.clear();
		for (Need &n : needs(l))
			w.needs.push_back(Wanted::Routed{ std::move(n), {}, true });
		other = true;
	} else
		for (Wanted::Routed &g : w.needs) {
			if (g.stale)
				continue;
			g.stale = std::any_of(held.begin(), held.end(), [&](const Name &n) { return reads_value(g.need, n); }) ||
				  std::any_of(coming.begin(), coming.end(), [&](const Name &n) { return reads_value(g.need, n); }) ||
				  std::any_of(heard.begin(), heard.end(), [&](const Peers::Changed &h) {
					  // (of the steps of an all-reduce, a record says by the step: Graph::steps_other)
					  return (h.lane < 0 || h.lane == l.k) && reads_node(g.need, h.x) && (g.need.of != Need::Of::round || h.steps.has(g.need.step));
				  });
		}
	for (Wanted::Routed &g : w.needs)
		if (g.stale) {
			std::vector<Want> ws = routes(l, g.need);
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
		for (const Wanted::Routed &g : w.needs)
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
		if (const Entry *e = x == id ? nullptr : peers.ev.answering_entry(x, now); e && gives(x, *e, n, &l).first)
			return true;
	return false;
}

// A sum (or a sum's slice) it lacks comes two ways: of a node that holds it, or made here of its parts. Its parts, while
// each it lacks is held by a node that answers or is to be made soon by one (the layout's way: each of its counterpart;
// an ask may wait at a node that is to make the part: node_subscribe.cpp), so that the parts on their way are not left
// for the sum as the first node of the stage is past the all-reduce, and that node is not asked by every other of the
// stage at once. While a part is only to come the sum is wanted too, lazily: asked of a node that holds it once one has
// held it for a poll period (ask_for). That ask is kept whether a node holds the sum at the moment or not: the period
// is of the parts' forecast, and a holder that falls quiet a moment, asked by many, does not begin it again. With a
// part no node that answers holds or is to make soon (one past the step keeps no part but the handoff's) and the sum
// held: the sum alone, of a node known to hold it. The sum that has begun to come stays while it is held there. With a
// part neither held nor to be made by a node known, and no node known to hold the sum: the parts, and the sum too,
// asked of its candidates in turn: one of them may hold it
void Node::want_sum(const Lane &l, std::vector<Want> &out, const Name &sum, const std::vector<Name> &parts) const
{
	if (held(l, sum))
		return;
	// each part it lacks: a node holds it; holds it or is to make it; holds it or is to make it soon
	bool held_all = true, promised_all = true, soon_all = true;
	for (const Name &n : parts)
		if (!held(l, n)) {
			const bool g = giver_known(l, n);
			held_all = held_all && g;
			promised_all = promised_all && (g || maker_known(l, n));
			soon_all = soon_all && (g || maker_known(l, n, true));
		}
	const bool sum_held = giver_known(l, sum);
	if (sum_held && (!soon_all || l.run->in.coming.count(sum))) {
		out.push_back(Want{ sum });
		return;
	}
	for (const Name &n : parts)
		want(l, out, n);
	// a part neither held nor to be made: the sum is looked for. Each part held or to come, and one only to come: both
	// ways stay open, the parts waited for and the sum asked of who holds it once that has lasted (lazy)
	if (!promised_all)
		out.push_back(Want{ sum });
	else if (!held_all)
		out.push_back(Want{ sum, -1, true });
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
	if (!a.gathered.empty() && !held(l, part_name(a.sum.request, res.shard, a.round, a.sum.step)))
		parts = a.gathered;
	for (const Name &p : a.parts)
		if (p.at != res.shard)
			parts.push_back(p);
	want_sum(l, out, a.sum, parts);
}

// ---- of whom

// The nodes a value is asked of: its candidates by the layout; of a checkpoint, the nodes on its shard, those whose
// record says their storage holds it, and those the layout has store its shard's weights (which keep the shard's
// checkpoints off it: node_copies.cpp); of the request, any node that said it has it (once had, it has it: what it said
// first will do); and the hint. But itself, and a requester not heard yet (its address comes with what it sends)
std::vector<int32_t> Node::candidates(const Want &w, const Lane *l) const
{
	const Name &n = w.name;
	std::vector<int32_t> xs;
	if (n.kind == Kind::snapshot) {
		xs = graph.nodes_on(n.at);
		if (n.round != packed_round && l)
			for (const auto &[x, e] : peers.ev.seen)
				if (const LaneRecord *r = layout.is_node(x) ? fresh_record(x, *l) : nullptr;
				    r && std::find(r->stored.begin(), r->stored.end(), std::pair<int32_t, int32_t>{ n.at, n.step }) != r->stored.end())
					xs.push_back(x);
		if (n.round != packed_round)
			for (int32_t x : graph.candidates(weights_name(n.at, 0)))
				xs.push_back(x);
	} else {
		xs = graph.candidates(n).list();
		if (n.kind == Kind::request && l)
			for (const auto &[x, e] : peers.ev.seen)
				if (layout.is_node(x) && (int)e.said.size() > l->k && e.said[(size_t)l->k].told.admission == l->told.admission && e.said[(size_t)l->k].rec.prompt)
					xs.push_back(x);
	}
	if (w.hint >= 0)
		xs.push_back(w.hint);
	std::vector<int32_t> out;
	for (int32_t x : xs)
		if (x >= 0 && x != id && (layout.is_node(x) || peers.ev.heard_of(x)) && std::find(out.begin(), out.end(), x) == out.end())
			out.push_back(x);
	return out;
}

// The node a value is taken of: one of its candidates xs that gives it by what it said of itself, a fact (gives). No
// node that is only to make it is among them, whatever it says: what a node will do is no reason to ask it before one
// that has the value, nor in place of looking for one (node_subscribe.cpp). Of several (Evidence::classified): last, the
// node it asked last; its counterpart by the layout (own); else by its place among its stage's nodes. -1: none known
int32_t Node::giver(const Want &w, const std::vector<int32_t> &xs, int32_t last, const Lane *l, int32_t own) const
{
	return peers.ev.classified(xs, l ? l->k : -1, now, [&](int32_t x, const Entry &e) { return gives(x, e, w.name, l); }, last, place(), own).node;
}

// its place among the nodes of its stage as Graph::nodes_of_stage lists them: its shard's rank, then its place on the
// shard; off a shard, its id. The askers whose counterpart does not give (it is absent, or makes the value no more) are
// spread by it over the nodes that do (by their ids they would not be: a shard's nodes' ids are alike modulo the
// shards)
uint32_t Node::place() const
{
	if (res.shard < 0)
		return (uint32_t)id;
	const std::vector<int32_t> &ns = graph.nodes_of_stage(layout.stage(res.shard));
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
	const int32_t mine = l->run->work.kv.cache;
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
	const Heard *h = peers.ev.fresh_said(x, e, l->k, now);
	return h && h->told.admission == l->told.admission && graph.holds(x, e.self, h->rec, l->told, l->terms.retention_steps, m);
}

// ---- asked, and taken

// what it lacks: its shard's weights, each lane's values, the request the coordinator takes in; the asks to a node go
// together
void Node::ask()
{
	AsksOut o;
	// a list short enough to be told from the one before by looking: that
	auto listed = [](const Fetch &f, const std::vector<Want> &ws) {
		return std::equal(ws.begin(), ws.end(), f.listed.begin(), f.listed.end(), [](const Want &w, const Name &n) { return w.name == n; });
	};
	std::vector<Want> weights;	// its shard's, pulled into its storage
	for (const Name &n : res.lacked())
		weights.push_back(Want{ n });
	ask_for(weights_in, weights, listed(weights_in, weights), nullptr, o);
	// the nodes of which what is heard is other than when it last settled: as they said, or by time alone
	std::vector<Peers::Changed> heard = std::exchange(peers.changed, {});
	for (int32_t x : peers.ev.turned(now))
		heard.push_back(Peers::Changed{ x });
	for (const Peers::Changed &h : heard)
		if (layout.is_node(h.x))
			peers.serial[(size_t)h.x]++;
	for (Lane &l : lanes_)
		if (l.run) {
			if (const Run::AskedBy by{ l.told, res.shard, role_.has_value(), peers.placed }; l.run->asked_by != by) {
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
	std::set<int32_t> makers;
	for (const auto &[x, a] : o.said)
		makers.insert(x);
	for (auto &[x, d] : o.out) {
		const uint64_t stamp = send(x, std::move(d));
		if (!makers.count(x) || o.split.count(x))
			continue;
		peers.ev.told_asks(x, stamp);
		for (const auto &[y, a] : o.said)
			if (y == x && a->said == 0)
				a->said = stamp;
	}
}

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

// the datagram of this settling's that asks x (its header with the lane's section first), begun if there is none; one
// full is sent, and another begun
Datagram &Node::ask_datagram(AsksOut &o, int32_t x, int lane)
{
	auto [it, first] = o.out.try_emplace(x);
	if (first || header_size(it->second) + ask_bytes > datagram_bytes) {
		if (!first) {
			send(x, std::move(it->second));
			o.split.insert(x);
		}
		it->second = head_to(x, lane, header_most);
		it->second.asking = true;
	}
	return it->second;
}

Node::Whom Node::whom_anew(const Want &w, Asked &a, const Lane *l, uint32_t turn) const
{
	Whom d;
	a.own = on_shard() ? graph.counterpart(w.name, res.shard, id) : -1;
	a.xs = candidates(w, l);
	d.x = giver(w, a.xs, a.to, l, a.own);
	d.taken = d.x >= 0;
	if (!d.taken)
		d.x = maker_to_ask(w, a.xs, a.to, l, a.own, a.lacked_since);
	d.with_maker = !d.taken && d.x >= 0;
	if (d.x < 0)
		d.x = peers.ev.next_in_turn(a.xs, now, turn, a.to, w.hint);
	return of_its_pieces(d, a);
}

// A piece of the value came of a node: it holds the value, a fact, whatever its record says, and what is missing of
// the value is asked of it while it answers, and no node is taken to give it by its record
Node::Whom Node::of_its_pieces(Whom d, const Asked &a) const
{
	if (!d.taken && a.from >= 0 && a.from != id && peers.ev.answering_entry(a.from, now))
		d = Whom{ a.from, true, false };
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
		const Entry *e = peers.ev.answering_on(x, l->k, now);
		Asked::Known k{ x, peers.serial[(size_t)x], e != nullptr, !e && !peers.ev.quiet(x, now), { 0, 0 }, 0 };
		if (e) {
			k.gives = gives(x, *e, w.name, l);
			k.maker = k.gives.first ? 0 : makes(x, *e, w.name, l, true) ? 2 : makes(x, *e, w.name, l) ? 1 : 0;	// (maker: what holds it makes it no more)
		}
		return k;
	};
	if (a.known_by != l->run->asked_serial) {
		a.known_by = l->run->asked_serial;
		a.own = on_shard() ? graph.counterpart(w.name, res.shard, id) : -1;
		a.xs = candidates(w, l);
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
						if (const Heard *h = peers.ev.fresh_said(k.x, l->k, now); !h || h->echo < a.lacked_since)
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
		if (whom_anew(w, b, l, turn) != d || b.xs != a.xs || b.own != a.own) {
			net.log(std::format("node {}: lane {}: what it kept of the candidates of {} is other than what is heard of them", id, l->k, w.name.str()));
			std::abort();
		}
	}
	return d;
}

// A value came, or was made here: what was made with it (Graph::made_together) and is lacked still is late once an
// answer's time has gone by, for its maker had it when this one was made. From then it is asked for each time (ask_for)
void Node::expect_made_with(Lane &l, const Name &n)
{
	if (!switches.asked_once)
		return;
	const uint64_t late = now + times.ask_again(terms.link);
	for (auto &[m, a] : l.run->in.asked)
		if ((a.late_at == 0 || a.late_at > late) && graph.made_together(n, m))
			a.late_at = late;
}

// Each value it lacks and has not asked for lately, of one node. Taken: of a node that gives it (giver), each time, what
// it gives lost. With none known it is looked for: each time the candidate after the one it was asked of last
// (Evidence::next_in_turn: the turn is the value's, whatever else its candidates are asked meanwhile), which gives it if
// it holds it; one that answered it has not is asked again at the value's next turn through them, the value made
// meanwhile or not. Where asks are kept (node_subscribe.cpp) the ask goes first to a node that is to make the value and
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
void Node::ask_for(Fetch &f, const std::vector<Want> &ws, bool same, const Lane *l, AsksOut &o)
{
	if (!same || f.relist) {
		std::vector<Name> names;
		for (const Want &w : ws)
			names.push_back(w.name);
		f.list(std::move(names));
	}
	const int lane = l ? l->k : -1;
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
	auto datagram_to = [&](int32_t x) -> Datagram & { return ask_datagram(o, x, lane); };
	const uint32_t turn = due.empty() ? 0 : place();
	for (Asked *due_now : due) {
		Asked &a = *due_now;
		const Want &w = ws[a.place()];
		if (a.lacked_since == 0)
			a.lacked_since = now;
		Whom d = whom(w, a, l, turn);
		// The value waits on a forecast: what makes it for this node is there and makes it soon, its counterpart
		// (own_makes_soon) or this node of parts to come (lazy). A node that holds it is seen: a fact, that the value
		// is made elsewhere, and it stays one whether that node answers on or not. It is not asked at once. A stage's
		// nodes are past a step a moment apart, and the first of them holds what the stage hands on and the sum alone
		// for that moment: asked then by every node that takes them, its link up carries the others' share and its
		// own next part waits behind. So the wait is late a poll period after the fact was first seen (late_at, kept
		// with the ask as long as the wait lasts; as it is late once a value made with it came), and what the wait
		// costs when its forecast fails is no more than that
		if (d.taken && (w.lazy || (d.x != a.own && a.from < 0 && own_makes_soon(w, a, l)))) {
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
		if (own >= 0 && own != x && peers.ev.ask_due(own, now) && !(peers.ev.answering_entry(own, now) && (!l || peers.ev.fresh_said(own, l->k, now))))
			datagram_to(own);
		// The value not taken of a holder, and holding the node up for a poll period (Want::holds_up: one asked ahead
		// of its step holds nothing up, and the nodes that take it too hold it a moment before it comes here; the
		// time is its computation's, not the ask's, which may be listed anew): it is looked for by name, of who holds it now
		// (Ask::ready: given if held, else nothing kept of the ask nor made for it). Each period of its counterpart and
		// the nodes of its own shard, which take what it takes and are the likeliest to hold it, and of one more of its
		// other candidates, in the value's turn. So a node that holds the value and whose record does not say so is
		// found, as it is by the search when no ask is kept. (A snapshot is its packer's own, and comes of one node: a
		// candidate for one is asked of itself, and its record says what its storage holds)
		auto look_on = [&](uint32_t off, uint32_t len) {
			if (taken || w.holds_up == HoldsUp::not_yet)
				return;
			const uint64_t since = w.holds_up == HoldsUp::stopped ? std::max(a.lacked_since, l->run->work.kv.stopped_at) : a.lacked_since;
			if (now - std::max(since, a.probed_at) < times.poll)
				return;
			a.probed_at = now;
			auto look = [&](int32_t o) {
				Datagram &to = datagram_to(o);
				if (w.name.kind != Kind::snapshot)
					to.asks.push_back(Ask{ w.name, off, len, true });
			};
			std::vector<int32_t> rest;
			for (int32_t o : xs)
				if (o == x)
					continue;
				else if (o != own && !graph.listed_on(o, res.shard))
					rest.push_back(o);
				else if (!peers.ev.quiet(o, now) || peers.ev.ask_due(o, now))
					look(o);
			if (const int32_t o = peers.ev.next_in_turn(rest, now, turn, a.looked, -1); o >= 0) {
				a.looked = o;
				look(o);
			}
		};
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
		// it waits at x to be made (no piece of it came: one that came says the value is there, and what is missing of it is
		// asked for, by its pieces, once none came for a while: Fetch::take), x has heard it, and none for no longer than a
		// poll period; and it has nothing new to say
		const uint64_t heard = a.said != 0 ? peers.ev.asks_heard(x) : 0;
		if (a.said != 0 && slot == f.coming.end() && heard >= a.said && heard + times.poll > now && !(a.late_at != 0 && now >= a.late_at) &&
		    w.hint < 0 && !graph.made_when_asked(name)) {
			look_on(0, times.window(peers.ev.link(x)));	// (it goes with what else waits at x, should an ask be said to x this time: ask_waiting)
			continue;
		}
		// the window from the first piece missing; of it, the pieces missing only (those that came after a lost one stay)
		const uint32_t window = times.window(peers.ev.link(x));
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
			o.said.emplace_back(x, &a);
		for (const Ask &g : gaps)
			datagram_to(x).asks.push_back(g);
		look_on(off, window);
	}
}

// a piece goes to who lacks its value, by its name: the shard it pulls, a lane whose request it is of, the request the
// coordinator takes in; one of a request in no lane here goes nowhere
void Node::take(const Piece &p, int32_t from)
{
	counts_.pieces_in++;
	bool taken = false;
	std::optional<std::vector<char>> whole;
	if (!p.name.request) {
		taken = weights_in.take(p, from, now, whole, switches.last_window_once);
		if (whole)
			res.put(p.name, std::move(*whole), store);
	}
	for (Lane &l : lanes_)
		if (p.name.request && l.run && l.told.request() == p.name.request && !held(l, p.name)) {
			whole.reset();
			taken = l.run->in.take(p, from, now, whole, switches.last_window_once) || taken;
			if (whole)
				put(l, p.name, std::move(*whole));
		}
	if (role_ && role_->intake && role_->intake->request == p.name.request) {
		whole.reset();
		taken = role_->intake->fetch.take(p, from, now, whole, switches.last_window_once) || taken;
		if (whole && !whole->empty())	// (an empty one is none: it is asked for again)
			role_->intake->values.put(request_name(role_->intake->request), std::move(*whole), Values::Kept::run);
	}
	counts_.pieces_unused += !taken;
}

}	// namespace protocol
