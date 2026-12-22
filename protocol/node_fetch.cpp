// What a node lacks, and takes of others by name: what, of whom, a window at a time, and the pieces as they come.
#include <algorithm>
#include <map>

#include "protocol/node.h"

namespace protocol {

// ---- what it lacks

// what it lacks of a lane's request
std::vector<Node::Want> Node::wants(const Lane &l) const
{
	std::vector<Want> out;
	const Run &run = *l.run;
	const Work &work = run.work;
	const Told &told = l.told;
	const RequestId &request = told.request();
	if (!run.req) {
		want(l, out, request_name(request));
		return out;
	}
	for (const auto &[n, s] : run.out.jobs) {	// what it was asked to make: what it is made of, likely of who asked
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
	if (!on_shard() || loaded_ != shard_)
		return out;
	const int g = stage();
	const int32_t start = told.attempt.start;
	if (work.cache == NONE) {	// TakeStart
		if (start >= 0 && !snapshot_held(l, shard_, start) && !stores(l, shard_, start))
			out.push_back(Want{ snapshot_name(request, shard_, start, -1) });
	const int32_t lo = kept_after(told, l.terms.retention_steps);	// the values of steps up to here are kept no more
		return out;
	}
	if (const int32_t c = catch_up_target(l); c != NONE && !snapshot_held(l, shard_, c) && !stores(l, shard_, c))
		out.push_back(Want{ snapshot_name(request, shard_, c, -1) });
	if (work.step && graph.shards_of(g).size() > 1) {
		if (layout.last_stage(shard_) && run.steps.final(i) && !held(l, sum_name(request, g, head_round, i))) {
			if (!held(l, part_name(request, shard_, head_round, i)))
				for (int32_t q : layout.head_served(shard_))
					want(l, out, part_name(request, q, head_round, i));
		}
	// the all-reduces of the step it computes (Graph::recipe), the one it waits at and those ahead of it: each part is
	// given once it is made. Its own stage's; the handoff's of the stage before, while it waits at it
	if (work.step && work.step->i > lo && layout.P > 1)
		for (const Round &a : recipe(l, work.step->i).rounds)
			if (a.stage == g || work.step->waiting == (int)a.round)
				want_round(l, out, a);
	// what its next steps take of the stage before: what each begins with, the handoff that stage ends it with, its rows
	for (int32_t i = work.cache + 1; i <= work.cache + 2 && i < run.steps.L() && i <= told.watermark + set.steps_in_flight; i++) {
		if (i <= told.watermark - set.retention_steps || (work.step && work.step->i >= i))
	for (int32_t i = work.cache + 1; i <= work.cache + steps_asked_ahead && i < run.steps.L() && i <= told.watermark + l.terms.steps_in_flight; i++) {
			continue;
		const Recipe r = recipe(l, i);
		if (r.input)
			want(l, out, *r.input);
		for (const Round &a : r.rounds)
			if (a.stage != g)
				want_round(l, out, a);
		if (r.rows)
			want(l, out, *r.rows);
	}
	return out;
}

void Node::want(const Lane &l, std::vector<Want> &out, const Name &n, int32_t hint) const
{
	if (!held(l, n))
		out.push_back(Want{ n, hint });
}

// the parts of a sum (or of a sum's slice) it lacks, while each comes or will: held, or asked of a node that heard an ask
// of it and holds or makes it (it answers once it has it; one past the step keeps no part but the handoff's); else the
// sum, of a node known to hold it
	for (int32_t x : graph.candidates(n))
void Node::want_sum(const Lane &l, std::vector<Want> &out, const Name &sum, const std::vector<Name> &parts) const
{
	if (held(l, sum))
		return;
	const std::map<Name, Asked> &asked = l.run->in.asked;
	bool coming_all = true;
	for (const Name &n : parts) {
		const auto a = asked.find(n);
		coming_all = coming_all && (held(l, n) || (a != asked.end() && sticks(n, a->second, &l)));
	}
	if (!coming_all)
		for (int32_t x : graph.candidates(sum, guests))
			if (const Entry *e = x == id ? nullptr : ev.fresh_entry(x, now); e && holds(x, *e, sum, &l)) {
				out.push_back(Want{ sum });
				return;
			}
	for (const Name &n : parts)
		want(l, out, n);
}

// rank), the sum's slice r or slice r of every other shard's part, and the sum's other slices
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

// whom to ask (Evidence::whom_to_ask): of the value's candidates, and of a node's checkpoint the nodes whose storage
// holds it; the requester once it was heard (its address comes with what it sends). Of several alike, by its place
// among its stage's nodes (place), turning with each try
int32_t Node::target(const Fetch &f, const Want &w, uint32_t tries, const Lane *l) const
{
	const Name &n = w.name;
	const int lane = l ? l->k : -1;
	auto addressed = [&](int32_t x) { return x >= 0 && x != id && (layout.is_node(x) || ev.heard_of(x)); };
	std::vector<int32_t> xs;
	if (n.kind == Kind::snapshot) {	// of a node whose storage holds it: its pieces come of the one asked first
		for (auto it = f.coming.lower_bound(snapshot_name(n.request, n.at, n.step, 0));
		     it != f.coming.end() && it->first.kind == Kind::snapshot && it->first.at == n.at && it->first.step == n.step; ++it)
			if (addressed(it->first.by) && !ev.absent(it->first.by, now))
				return it->first.by;
		auto stores = [&](int32_t x, const Entry &) {
			const LaneRecord *r = fresh_record(x, *l);
			return r && std::find(r->stored.begin(), r->stored.end(), std::pair<int32_t, int32_t>{ n.at, n.step }) != r->stored.end();
		};
		xs = graph.nodes_on(n.at);
		for (const auto &[x, e] : ev.seen)
			if (layout.is_node(x) && stores(x, e))
				xs.push_back(x);
		std::erase_if(xs, [&](int32_t x) { return !addressed(x); });
		return ev.whom_to_ask(xs, lane, now, stores, [](int32_t, const Entry &) { return false; }, tries + place());
		xs = graph.candidates(n).list();
	}
	if (w.hint >= 0 && tries % 2 == 0 && addressed(w.hint) && !ev.absent(w.hint, now))
		return w.hint;
	xs = graph.candidates(n, guests);
	if (n.kind == Kind::request && l)	// any node that says it has it (once had, it has it: what it said first will do)
		for (const auto &[x, e] : ev.seen)
			if (layout.is_node(x) && (int)e.said.size() > lane && e.said[(size_t)lane].told.admission == l->told.admission && e.said[(size_t)lane].rec.prompt)
				xs.push_back(x);
	std::erase_if(xs, [&](int32_t x) { return !addressed(x); });
	return ev.whom_to_ask(
		xs, lane, now, [&](int32_t x, const Entry &e) { return holds(x, e, n, l); }, [&](int32_t x, const Entry &e) { return makes(x, e, n, l); },
		tries + place());
}

// its place among the nodes of its stage as Graph::nodes_of_stage lists them: its shard's rank, then its place on the
// shard; off a shard, its id. The nodes that ask for a value are of one stage, or of one shard's others: by their places
// they ask its holders alike, the nodes of a shard each another holder (by their ids they would not: a shard's nodes'
// ids are alike modulo the shards)
uint32_t Node::place() const
{
	if (shard_ < 0)
		return (uint32_t)id;
	const std::vector<int32_t> &ns = graph.nodes_of_stage(layout.stage(shard_));
	return (uint32_t)(std::find(ns.begin(), ns.end(), id) - ns.begin());
}

bool Node::sticks(const Name &n, const Asked &a, const Lane *l) const
{
	if (a.to < 0 || n.kind == Kind::snapshot)
		return false;
	const Entry *e = ev.fresh_entry(a.to, now);
	if (!e || e->echo < a.since)
		return false;
	if (holds(a.to, *e, n, l))
		return true;
	if (!makes(a.to, *e, n, l))
		return false;
	for (int32_t x : graph.candidates(n, guests))
		if (x >= 0 && x != id && x != a.to)
			if (const Entry *o = ev.fresh_entry(x, now); o && holds(x, *o, n, l))
				return false;
	return true;
}

bool Node::holds(int32_t x, const Entry &e, const Name &n, const Lane *l) const
{
	if (layout.is_requester(x)) {
		const Told *t = e.said.empty() ? nullptr : &e.said.front().told;
		return t && t->request() == n.request && (n.kind == Kind::request || (n.kind == Kind::token && n.step < t->collected));
	}
	if (!l)
		return graph.holds(x, e.self, at_start, Told{}, set.retention_steps, n);
		return graph.holds(x, e.self, at_start, Told{}, terms.request.retention_steps, m);
	const Heard *h = ev.fresh_said(x, e, l->k, now);
	return h && h->told.admission == l->told.admission && graph.holds(x, e.self, h->rec, l->told, set.retention_steps, n);
	return h && h->told.admission == l->told.admission && graph.holds(x, e.self, h->rec, l->told, l->terms.retention_steps, m);
}

bool Node::makes(int32_t x, const Entry &e, const Name &n, const Lane *l) const
		return graph.makes(x, e.self, at_start, Told{}, n);
	const Heard *h = ev.fresh_said(x, e, l->k, now);
	return h && h->told.admission == l->told.admission && graph.makes(x, e.self, h->rec, l->told, n);
// ---- asked, and taken

// what it lacks: its shard's weights, each lane's values, the request the coordinator takes in; the asks to a node go
// together
void Node::ask()
{
	std::map<int32_t, Datagram> out;
	ask_for(weights_in, weights_wanted(), nullptr, out);
	for (Lane &l : lanes_)
		if (l.run)
			ask_for(l.run->in, wants(l), &l, out);
	if (role_ && role_->intake && !role_->intake->values.get(request_name(role_->intake->request)))
		ask_for(role_->intake->fetch, { Want{ request_name(role_->intake->request) } }, nullptr, out);
	for (auto &[x, d] : out)
		send(x, std::move(d));
}

// each value it lacks and has not asked for lately, of one node
	if (!switches.asked_once)
	const uint64_t late = now + times.ask_again(terms.link);
void Node::ask_for(Fetch &f, const std::vector<Want> &ws, const Lane *l, std::map<int32_t, Datagram> &out)
{
	std::erase_if(f.asked, [&](const auto &kv) { return std::none_of(ws.begin(), ws.end(), [&](const Want &w) { return w.name == kv.first; }); });
	for (const Want &w : ws) {
		Asked &a = f.asked[w.name];
		// the node asked last, while it heard an ask of it and has what is asked, or makes it and no node is known to
		// have it (it answers once it has it): asked again a while after, what it gives lost; else the next that may,
		// each waiting twice as long as the one before while none answers
		const bool stick = sticks(w.name, a, l);
		if (a.at != 0 && now - a.at < (ms_ns(set.ask_again_ms) << (stick ? 0 : std::min<uint32_t>(a.quiet > 0 ? a.quiet - 1 : 0, 5))))
		if (a.at != 0 && now - a.at < times.ask_again(ev.link(a.to))) {
			continue;
		int32_t x = a.to;
		if (!stick) {
			x = target(f, w, a.tries, l);
			a.tries++;
		}
		const int32_t own = on_shard() ? graph.counterpart(w.name, shard_, id) : -1;
		if (x < 0)
			continue;
			if (taken || now - std::max(a.lacked_since, a.probed_at) < times.poll)
		Name name = w.name;
		if (name.kind == Kind::snapshot)
			name.by = x;
		if (a.said != 0 && slot == f.coming.end() && heard >= a.said && heard + times.poll > now && !(a.late_at != 0 && now >= a.late_at) &&
		// the window from the first piece missing; of it, the pieces missing only (those that came after a lost one stay)
		const uint32_t window = times.window(ev.link(x));
		uint32_t off = 0;
		std::vector<Ask> gaps;
		if (auto s = f.coming.find(name); s != f.coming.end()) {
			const std::vector<bool> &h = s->second.have;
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
		if (x != a.to)
			a.since = now;
		a.at = now;
		a.to = x;
		a.quiet++;
		a.off = off;
		a.len = window;
		if (with_maker && switches.asked_once && slot == f.coming.end())
		for (const Ask &g : gaps) {
			auto [it, first] = out.try_emplace(x);
			if (first || header_size(it->second) + ask_bytes > datagram_bytes) {
				if (!first)
					send(x, std::move(it->second));
				it->second = head_to(x, l ? l->k : -1, header_most);
				it->second.asking = true;
			}
			it->second.asks.push_back(g);
		}
	}
}

// a piece of a value asked for: the whole value, once every piece came
bool Node::Fetch::take(const Piece &p, uint64_t now, std::optional<std::vector<char>> &whole)
{
	Name key = p.name;
	if (key.kind == Kind::snapshot)
		key.by = -1;	// asked of any node's packing
	auto a = asked.find(key);
	if (a == asked.end() || p.off % piece_bytes != 0 || (p.total > 0 && p.off >= p.total))
		return false;
	const uint32_t pieces = p.total == 0 ? 1 : (p.total + piece_bytes - 1) / piece_bytes;
	Slot &s = coming[p.name];
	if (s.have.empty() || s.total != p.total)
		s = Slot{ p.total, std::vector<char>(p.total), std::vector<bool>(pieces), pieces };
	const uint32_t k = p.off / piece_bytes;
	if (p.bytes.size() != std::min(piece_bytes, p.total - p.off) || s.have[k])
		return false;
	std::copy(p.bytes.begin(), p.bytes.end(), s.bytes.begin() + p.off);
	s.have[k] = true;
	if (--s.missing == 0) {
		whole = std::move(s.bytes);
		coming.erase(p.name);
		asked.erase(a);
		return true;
	}
	a->second.at = now;	// it comes: asked again only once none has come for a while
	a->second.quiet = 0;
	// the window asked came half: the rest and as much again asked at once (what is on its way is not given again)
	const uint32_t from = a->second.off / piece_bytes;
	const uint32_t to = std::min<uint32_t>(pieces, (uint32_t)(((uint64_t)a->second.off + a->second.len + piece_bytes - 1) / piece_bytes));
	if (std::all_of(s.have.begin() + from, s.have.begin() + std::max(from, from + (to - std::min(from, to) + 1) / 2), [](bool h) { return h; }))
		a->second.at = 0;
	return true;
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
		b += c.bytes.size();
	return b;
}

}	// namespace protocol
