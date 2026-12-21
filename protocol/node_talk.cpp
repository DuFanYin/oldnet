// A node's datagrams: what it hears, what it answers, what it asks for, and, holding the coordinator's role, its polls
// and its decisions.
#include <algorithm>
#include <cstdlib>
#include <format>

#include "protocol/node.h"

namespace protocol {

void Node::message(uint64_t t, int from, std::vector<char> &&bytes)
{
	now = std::max(now, t);
	Datagram d;
	if (!decode(bytes, d))
		return;
	d.from = from;
	counts_.datagrams_in++;
	// an echo of another process's stamp, of its incarnation or a later one: its storage was wiped (it gave the incarnation
	// again), and the others heard a process before it; it takes the incarnation after, which its storage keeps for its
	// next start
	if (d.echo.t != 0 && d.echo.life != ev.life && d.echo.life.incarnation >= ev.life.incarnation) {
		ev.life.incarnation = d.echo.life.incarnation + 1;
		store.incarnation_put(ev.life.incarnation);
	}
	ev.own_echo(d);
	hear(std::move(d));
	settle();
}

void Node::tick(uint64_t t)
{
	now = std::max(now, t);
	// a poll period's work: what walks the nodes heard, the coordinator's decisions among it (a node's work for a datagram
	// or a tick is the same at any number of nodes)
	if (now - period_at >= ms_ns(set.poll_ms)) {
		period_at = now;
		for (auto g = gave.begin(); g != gave.end();) {	// what left a timeout ago: asked again, it was lost
			std::erase_if(g->second, [&](const auto &kv) { return now > kv.second.left + ev.timeout; });
			g = g->second.empty() ? gave.erase(g) : std::next(g);
		}
		heard_by_others = others_hear();
		listened = listened || now - born > ev.timeout;
		forget_requesters();
		if (role_)
			decide();
		else
			probe();
	}
	if (role_)
		coordinate();
	settle();
}

// ---- what comes in

void Node::hear(Datagram &&d)
{
	const bool node = layout.is_node(d.from);
	if (d.from == id || (!node && !layout.is_requester(d.from)))
		return;
	for (const Section &s : d.sections)
		if (!node)
			hear_requester(s);
		else if (s.lane < lanes_.size())
			tell(lanes_[s.lane], s.told);
	// a requester more than it keeps what they said of: it is heard again once another is forgotten
	const auto first = ev.seen.lower_bound(layout.N);
	if (node || ev.seen.count(d.from) || std::distance(first, ev.seen.end()) < set.requesters_heard) {
		const bool newer = ev.heard(d, now);
		if (node && newer)
			note_shard(d.from, d.self.shard, d.self.role);
		if (node && d.stamp == ev.seen.at(d.from).theirs) {	// the latest it said
			if (d.self.role) {
				coordinators[d.from] = d.wish;
				for (const Guest &g : d.guests)
					note_shard(g.node, g.shard, false);
			} else
				coordinators.erase(d.from);
		}
		// a requester that heard of no coordinator takes it as the one
		listened = listened || (!node && d.self.coordinator == id);
	}
	if (d.piece)
		take(*d.piece);
	if (d.asking || !d.asks.empty())
		answer(d);
}

// what it has and whether it has all, wherever its request is; and what it heard of the lane it is in
void Node::hear_requester(const Section &s)
{
	if (s.told.admission.epoch != 0 && s.lane < lanes_.size())
		tell(lanes_[s.lane], s.told);
	for (Lane &l : lanes_)
		if (l.told.live() && l.told.request() == s.told.request()) {
			Told t = l.told;
			t.done = s.told.done;
			t.collected = s.told.collected;
			tell(l, t);
		}
}

// node x is on shard q (-1, or holding the coordinator's role: on none); a node not on its home is a guest of its shard
void Node::note_shard(int32_t x, int32_t q, bool role)
{
	if (!layout.is_node(x) || x == id)
		return;
	for (auto it = guests.begin(); it != guests.end();) {
		it->second.erase(x);
		it = it->second.empty() ? guests.erase(it) : std::next(it);
	}
	if (!role && q >= 0 && q < layout.S && q != layout.home(x))
		guests[q].insert(x);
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
		if (whole)
			put_weights(p.name, std::move(*whole));
	}
	for (Lane &l : lanes_)
		if (p.name.request && l.run && l.told.request() == p.name.request && !held(l, p.name)) {
			whole.reset();
			taken = l.run->in.take(p, now, whole) || taken;
			if (whole)
				put(l, p.name, std::move(*whole));
		}
	if (role_ && role_->intake && role_->intake->request == p.name.request) {
		whole.reset();
		taken = role_->intake->fetch.take(p, now, whole) || taken;
		if (whole)
			role_->intake->bytes = std::move(*whole);
	}
	counts_.pieces_unused += !taken;
}

// each ask: given, or answered once it has it; the asker is answered at once that it was heard (what it gives waits for
// its link up). What is of a request in no lane here it does not have, and will not
void Node::answer(const Datagram &d)
{
	for (const Ask &a : d.asks) {
		const Awaited wait{ a.off, a.len, now, d.echo.t };
		if (!a.name.request) {
			if (a.name.kind != Kind::weights)
				continue;
			auto it = weights_out.served.find(a.name);
			if (it != weights_out.served.end())
				it->second.used = now;
			else if (stored_shards.count(a.name.at))
				weights_out.served[a.name] = Served{ {}, false, false, now, d.from };
			if (it != weights_out.served.end() && it->second.made)
				give(d.from, a, it->second.bytes, d.echo.t);
			else
				weights_out.awaited[a.name][d.from] = wait;
			continue;
		}
		Lane *of = nullptr;	// a lane its request is in: of two, one that holds it
		const std::vector<char> *b = nullptr;
		std::optional<std::vector<char>> cut;
		for (Lane &l : lanes_)
			if (l.run && l.told.request() == a.name.request && !b) {
				of = &l;
				b = held(l, a.name);
				if (!b && (cut = slice_held(l, a.name)))
					b = &*cut;
			}
		if (!of)
			continue;
		if (!b) {
			make_for(*of, a.name, d.from);
			of->run->out.awaited[a.name][d.from] = wait;
			continue;
		}
		if (auto it = of->run->out.served.find(a.name); it != of->run->out.served.end())
			it->second.used = now;
		give(d.from, a, *b, d.echo.t);
	}
	if (d.asking)
		send(d.from, head_to(d.from, d.asks.empty() ? -1 : lane_of(d.asks.front().name.request), datagram_bytes));
}

// the pieces of the window asked, each to go in a datagram of its own, behind what it gave before: but those waiting
// already, and those that may be on their way, sent after the latest the asker heard (echo) and less than two trips
// after they left its link up (the ask crossed them; one asked later than that was lost)
void Node::give(int32_t to, const Ask &a, const std::vector<char> &bytes, uint64_t echo)
{
	const auto g = gave.find({ to, a.name });
	const uint64_t crossing = 2 * ms_ns(trip_ms(set));
	for (uint32_t off : pieces_asked(a, (uint32_t)bytes.size(), (uint32_t)set.window_kb * 1024)) {
		if (g != gave.end())
			if (auto s = g->second.find(off); s != g->second.end() && s->second.stamp > echo && now < s->second.left + crossing)
				continue;
		if (queued.insert({ to, a.name, off }).second)
			outbox.push_back(Queued{ to, piece_at(a.name, bytes, off) });
	}
}

void Node::drain()
{
	while (!outbox.empty() && link_free < now + tick_ns()) {
		Queued q = std::move(outbox.front());
		outbox.pop_front();
		if (!q.again)
			queued.erase({ q.to, q.piece.name, q.piece.off });
		if (ev.absent(q.to, now))
			continue;
		if (!q.again && q.piece.total <= piece_bytes)
			outbox.push_back(Queued{ q.to, q.piece, true });
		Datagram d = head_to(q.to, lane_of(q.piece.name.request), header_most);
		const std::pair<int32_t, Name> key{ q.to, q.piece.name };
		const uint32_t off = q.piece.off;
		d.piece = std::move(q.piece);
		const uint64_t stamp = send(q.to, std::move(d));
		gave[key][off] = Gave{ stamp, link_free };
	}
}

void Node::make_for(Lane &l, const Name &n, int32_t from)
{
	const Run &run = *l.run;
	std::map<Name, Served> &served = l.run->out.served;
	if (auto it = served.find(n); it != served.end()) {
		it->second.used = now;
		return;
	}
	bool can = false;
	switch (n.kind) {
	case Kind::part:
		can = n.round == head_round && n.at == shard_ && !layout.last_stage(shard_) && run.req && n.step < run.steps.L();
		break;
	case Kind::rows: can = run.req && layout.holds_tables(id, n.at) && n.step < run.steps.L(); break;
	case Kind::snapshot: can = n.by == id && stores(l, n.at, n.step); break;
	default: break;
	}
	if (can)
		served[n] = Served{ {}, false, false, now, from };
}

uint64_t Node::send(int32_t to, Datagram &&d)
{
	if (d.asking)
		ev.asking(to, now);
	stamped = std::max(now, stamped + 1);
	d.stamp = Stamp{ ev.life, stamped };
	std::vector<char> b = encode(d);
	counts_.datagrams_out++;
	counts_.bytes_out += b.size();
	link_free = std::max(link_free, now) + (uint64_t)((double)(b.size() + device::ip_udp_header_bytes) * 8e3 / set.up_mbit);
	net.send(to, std::move(b));
	return stamped;
}

Datagram Node::head_to(int32_t to, int first, size_t most)
{
	Datagram d;
	d.from = id;
	d.echo = ev.echo_for(to);
	d.self = self_;
	if (role_)
		if (auto w = role_->wishes.find(to); w != role_->wishes.end())
			d.wish = w->second;
	size_t size = header_size(d);
	auto add = [&](const Lane &l) {
		Section s{ (uint8_t)l.k, l.told, l.rec };
		if (!d.sections.empty() && size + section_size(s) > most)
			return false;
		size += section_size(s);
		d.sections.push_back(std::move(s));
		return true;
	};
	if (first >= 0)
		add(lanes_[(size_t)first]);
	const uint32_t C = (uint32_t)lanes_.size(), turn = lane_turn++;
	for (uint32_t i = 0; i < C; i++)
		if (const uint32_t k = (turn + i) % C; (int)k != first && !add(lanes_[k]))
			break;
	return d;
}

// ---- what it asks for

void Node::want(const Lane &l, std::vector<Want> &out, const Name &n, int32_t hint) const
{
	if (!held(l, n))
		out.push_back(Want{ n, hint });
}

// the parts of a sum (or of a sum's slice) it lacks, while each comes or will: held, or asked of a node that heard an ask
// of it and holds or makes it (it answers once it has it; one past the step keeps no part but the handoff's); else the
// sum, of a node known to hold it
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

// an all-reduce of stage sg's parts it takes part in: whole, the sum or every other shard's part; in slices (r: its
// rank), the sum's slice r or slice r of every other shard's part, and the sum's other slices
void Node::want_round(const Lane &l, std::vector<Want> &out, int sg, uint8_t j, int32_t i) const
{
	const RequestId &request = l.told.request();
	const Name sum = sum_name(request, sg, j, i);
	if (held(l, sum))
		return;
	const bool s = sliced(l, sg, j, i);
	const int r = layout.rank(shard_);
	std::vector<Name> parts;
	for (int32_t q : graph.shards_of(sg))
		if (q != shard_)
			parts.push_back(s ? slice_name(part_name(request, q, j, i), r) : part_name(request, q, j, i));
	if (!s) {
		want_sum(l, out, sum, parts);
		return;
	}
	want_sum(l, out, slice_name(sum, r), parts);
	for (int k = 0; k < layout.P; k++)
		if (k != r)
			want(l, out, slice_name(sum, k));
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
	for (const auto &[n, s] : run.out.served) {	// what it was asked to make: what it is made of, likely of who asked
		if (s.made || s.making)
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
		return out;
	}
	if (const int32_t c = catch_up_target(l); c != NONE && !snapshot_held(l, shard_, c) && !stores(l, shard_, c))
		out.push_back(Want{ snapshot_name(request, shard_, c, -1) });
	// the step's all-reduces, the one it waits at and those ahead of it: each part is given once it is made
	if (work.step && graph.shards_of(g).size() > 1) {
		const int32_t i = work.step->i;
		if (work.step->waiting == handoff_round)
			want_round(l, out, g - 1, handoff_round, i);
		for (uint8_t j = 0; j < (uint8_t)cmp.allreduce_bytes(g).size(); j++)
			want_round(l, out, g, j, i);
		if (layout.last_stage(shard_) && run.steps.final(i) && !held(l, sum_name(request, g, head_round, i))) {
			if (!held(l, part_name(request, shard_, head_round, i)))
				for (int32_t q : layout.head_served(shard_))
					want(l, out, part_name(request, q, head_round, i));
			want_round(l, out, g, head_round, i);
		}
	}
	// the inputs of its next steps
	for (int32_t i = work.cache + 1; i <= work.cache + 2 && i < run.steps.L() && i <= told.watermark + set.steps_in_flight; i++) {
		if (i <= told.watermark - set.retention_steps || (work.step && work.step->i >= i))
			continue;
		if (g == 0) {
			if (i >= run.steps.M() && !run.tokens.count(i - 1))
				want(l, out, token_name(request, i - 1));
		} else {
			want(l, out, handed_name(request, g - 1, i));
			if (graph.hands_off(g - 1))
				want_round(l, out, g - 1, handoff_round, i);
		}
		if (graph.takes_rows(id, g))
			want(l, out, rows_name(request, g, i));
	}
	return out;
}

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
		xs = graph.nodes_on(n.at, guests);
		for (const auto &[x, e] : ev.seen)
			if (layout.is_node(x) && stores(x, e))
				xs.push_back(x);
		std::erase_if(xs, [&](int32_t x) { return !addressed(x); });
		return ev.whom_to_ask(xs, lane, now, stores, [](int32_t, const Entry &) { return false; }, tries + place());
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
	const std::vector<int32_t> ns = graph.nodes_of_stage(layout.stage(shard_), guests);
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
	const Heard *h = ev.fresh_said(x, e, l->k, now);
	return h && h->told.admission == l->told.admission && graph.holds(x, e.self, h->rec, l->told, set.retention_steps, n);
}

bool Node::makes(int32_t x, const Entry &e, const Name &n, const Lane *l) const
{
	if (!layout.is_node(x))
		return false;
	if (!l || n.kind == Kind::rows)	// of no request, or made by the layout alone
		return graph.makes(x, e.self, at_start, Told{}, n);
	const Heard *h = ev.fresh_said(x, e, l->k, now);
	return h && h->told.admission == l->told.admission && graph.makes(x, e.self, h->rec, l->told, n);
}

// what it lacks: its shard's weights, each lane's values, the request the coordinator takes in; the asks to a node go
// together
void Node::ask()
{
	std::map<int32_t, Datagram> out;
	ask_for(weights_in, weights_wanted(), nullptr, out);
	for (Lane &l : lanes_)
		if (l.run)
			ask_for(l.run->in, wants(l), &l, out);
	if (role_ && role_->intake && role_->intake->bytes.empty())
		ask_for(role_->intake->fetch, { Want{ request_name(role_->intake->request) } }, nullptr, out);
	for (auto &[x, d] : out)
		send(x, std::move(d));
}

// each value it lacks and has not asked for lately, of one node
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
			continue;
		int32_t x = a.to;
		if (!stick) {
			x = target(f, w, a.tries, l);
			a.tries++;
		}
		if (x < 0)
			continue;
		Name name = w.name;
		if (name.kind == Kind::snapshot)
			name.by = x;
		// the window from the first piece missing; of it, the pieces missing only (those that came after a lost one stay)
		const uint32_t window = (uint32_t)set.window_kb * 1024;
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

// at each poll period: a node of its shard; a coordinator it has not heard of lately; with no coordinator believed, the
// nodes before it in the order, whatever they said before: whether one of them can take the role decides whether it may
void Node::probe()
{
	std::vector<int32_t> peers;
	if (shard_ >= 0)
		for (int32_t x : graph.nodes_on(shard_, guests))
			if (x != id)
				peers.push_back(x);
	auto ask_of = [&](int32_t x) {
		Datagram d = head_to(x, -1, datagram_bytes);
		d.asking = true;
		send(x, std::move(d));
	};
	if (!peers.empty())
		ask_of(peers[probe_turn++ % peers.size()]);
	for (const auto &[x, w] : coordinators)	// a coordinator gone quiet: asked, to be heard again or found absent
		if (x != id && !ev.fresh(x, now) && !ev.absent(x, now))
			ask_of(x);
	if (coordinator() < 0)
		for (int32_t x : preds())
			ask_of(x);
}

// a requester not heard for a timeout is forgotten, but one whose request is in a lane: whether it is there decides whether
// the lane is free (admit)
void Node::forget_requesters()
{
	for (auto it = ev.seen.lower_bound(layout.N); it != ev.seen.end();) {
		const int32_t x = it->first;
		if (!ev.fresh(x, now))
			ev.asking(x, now);
		const bool in_lane = std::any_of(lanes_.begin(), lanes_.end(), [&](const Lane &l) { return l.told.live() && l.told.request().requester == x; });
		it = ev.absent(x, now) && !in_lane ? ev.seen.erase(it) : std::next(it);
	}
}

// ---- the coordinator's role

void Node::poll(int32_t x)
{
	const std::vector<Guest> gs = layout.is_node(x) ? guests_for(x) : std::vector<Guest>{};
	int first = -1;
	for (const Lane &l : lanes_)	// a requester's: the lane its request is in
		if (l.told.request().requester == x)
			first = l.k;
	Datagram d = head_to(x, first, datagram_bytes - 8 * gs.size());
	d.asking = true;
	d.guests = gs;
	send(x, std::move(d));
	if (layout.is_node(x) && !ev.fresh(x, now))
		role_->unheard[x].at = now;
}

// every node asked once each half timeout, a few at a time (all at once as it takes the role: Role::poll_now): a tick's
// share of a period's polls; and those not heard since, again
void Node::coordinate()
{
	Role &r = *role_;
	const uint64_t every = std::max<uint64_t>(1, ev.timeout / 2 / (uint64_t)layout.N);
	int k = 0;
	for (; r.poll_time + every <= now && k < layout.N; k++) {
		r.poll_time += every;
		const int32_t x = (int32_t)(r.poll_at++ % (uint32_t)layout.N);
		if (x != id)
			poll(x);
	}
	if (k == layout.N)
		r.poll_time = now;
	for (auto it = r.unheard.begin(); it != r.unheard.end();) {
		if (ev.fresh(it->first, now) || ev.absent(it->first, now)) {
			it = r.unheard.erase(it);
			continue;
		}
		if (now - it->second.at >= ms_ns(set.ask_again_ms) << std::min<uint32_t>(it->second.times, 5)) {
			it->second.times++;
			poll(it->first);
		}
		++it;
	}
}

std::vector<Believed> Node::believed(const Lane &l) const
{
	std::vector<Believed> out;
	out.push_back(Believed{ id, &self_, &l.rec });
	for (const auto &[x, e] : ev.seen)
		if (const LaneRecord *r = layout.is_node(x) && x != id && ev.fresh(x, now) ? fresh_record(x, l) : nullptr)
			out.push_back(Believed{ x, &e.self, r });
	return out;
}

// its decisions, each period: of each lane's request, as if it were alone; of the nodes, whatever the requests (Assign);
// and whether the requesters of those in the lanes are there. A request it does not have yet is left as it is
void Node::decide()
{
	for (Lane &l : lanes_) {
		if (l.run && l.run->req)
			decide_on(l);
		if (const int32_t x = l.told.request().requester; l.told.live() && !ev.fresh(x, now)) {
			ev.asking(x, now);
			if (ev.heard_of(x))
				poll(x);
		}
	}
	if (ev.settled(id, now))
		assign();
}

// Advance, the low watermark; once every node is heard or absent, Recompute
void Node::decide_on(Lane &l)
{
	Told &told = l.told;
	View v(graph, l.run->steps, told, set.retention_steps, believed(l));
	if (const auto c = v.advance(); c && *c > told.completed) {
		net.log(std::format("node {}: request {}: checkpoint {} completed", id, told.request().str(), *c));
		told.completed = *c;
	}
	told.watermark = std::max(told.watermark, v.lowest());
	if (!ev.settled_on(l.k, id, now))
		return;
	for (int32_t q = 0; q < layout.S; q++)
		if (v.stalled(q)) {
			const Attempt a{ told.attempt.number + 1, v.new_start() };
			net.log(std::format("node {}: request {}: shard {} stalled: attempt {} from {}", id, told.request().str(), q, a.number, a.start));
			told.attempt = a;
			told.watermark = a.start;
			counts_.recomputations++;
			for (int32_t x = 0; x < layout.N; x++)	// told at once
				if (x != id)
					role_->poll_now.insert(x);
			return;
		}
}

// Assign: a shard no node serves is given one that can be spared, of a shard served by two, the storage of which holds it
// if one does. A node wished onto a shard before serves it already, while its shard keeps another node and it has not
// said it is there (what it says comes after the wish; whether it can be spared turns as its shard follows an attempt)
void Node::assign()
{
	std::map<int32_t, const Self *> on;	// the nodes on shards
	std::vector<size_t> serving((size_t)layout.S);
	for (const auto &[x, e] : ev.seen)
		if (layout.is_node(x) && x != id && ev.fresh(x, now) && !e.self.role && e.self.shard >= 0 && e.self.shard < layout.S) {
			on[x] = &e.self;
			serving[(size_t)e.self.shard]++;
		}
	std::map<int32_t, int32_t> wishes;
	auto wish = [&](int32_t x, int32_t q) {
		wishes[x] = q;
		serving[(size_t)on.at(x)->shard]--;
		serving[(size_t)q]++;
	};
	for (const auto &[x, q] : role_->wishes)
		if (auto it = on.find(x); it != on.end() && it->second->shard != q && serving[(size_t)it->second->shard] >= 2)
			wish(x, q);
	for (int32_t q = 0; q < layout.S; q++) {
		if (serving[(size_t)q] > 0)
			continue;
		int32_t best = -1;
		bool best_stores = false;
		for (const auto &[x, s] : on) {
			if (!s->spare || serving[(size_t)s->shard] < 2 || wishes.count(x))
				continue;
			const bool stores = x < (int32_t)layout.stores.size() && layout.stores[(size_t)x].count(q);
			if (best < 0 || (stores && !best_stores)) {
				best = x;
				best_stores = stores;
			}
		}
		if (best >= 0)
			wish(best, q);
	}
	const std::map<int32_t, int32_t> before = std::move(role_->wishes);
	role_->wishes = std::move(wishes);
	for (const auto &[x, q] : role_->wishes)	// told at once
		if (auto it = before.find(x); it == before.end() || it->second != q) {
			net.log(std::format("node {}: node {} to shard {}", id, x, q));
			role_->poll_now.insert(x);
		}
}

const Told *Node::waiting(int32_t x) const
{
	const auto e = ev.seen.find(x);
	const Told *t = e == ev.seen.end() || e->second.said.empty() || ev.absent(x, now) ? nullptr : &e->second.said.front().told;
	if (!t || t->request().requester != x || t->done)
		return nullptr;
	return std::any_of(lanes_.begin(), lanes_.end(), [&](const Lane &l) { return l.told.admission.epoch != 0 && l.told.request() == t->request(); }) ? nullptr : t;
}

// Admission: a request that waits goes into a free lane, under an epoch later than any. One at a time, of the requesters
// that wait each in its turn, it takes the request itself in first: from its admission on it has what it decides of. A
// lane is free that no request was in or whose request is done; with none, one whose requester is absent (the request is
// of no use to anyone, and is left to go on until another needs its lane). It admits once it has heard every node, of every lane, or
// takes it as absent: no node it believes was told of a later admission than it was; and what the requester said last,
// as evidence, is that it waits
bool Node::admit()
{
	std::optional<Role::Intake> &in = role_->intake;
	auto free = std::find_if(lanes_.begin(), lanes_.end(), [&](const Lane &l) { return !l.told.live(); });
	if (free == lanes_.end())
		free = std::find_if(lanes_.begin(), lanes_.end(), [&](const Lane &l) { return ev.absent(l.told.request().requester, now); });
	const Told *t = in ? waiting(in->request.requester) : nullptr;
	if (in && (free == lanes_.end() || !t || t->request() != in->request)) {
		in.reset();
		return true;
	}
	if (free == lanes_.end())
		return false;
	if (!in) {
		int32_t next = -1;	// the first after the last one's, else the first
		for (auto it = ev.seen.lower_bound(layout.N); it != ev.seen.end(); ++it)
			if (waiting(it->first) && (next < 0 || (next <= role_->turn && it->first > role_->turn)))
				next = it->first;
		if (next < 0)
			return false;
		role_->turn = next;
		in.emplace().request = waiting(next)->request();
		return true;
	}
	if (in->bytes.empty() || !ev.fresh_said(in->request.requester, 0, now))
		return false;
	uint32_t epoch = 0;
	for (const Lane &l : lanes_) {
		if (!ev.settled_on(l.k, id, now))
			return false;
		epoch = std::max(epoch, l.told.admission.epoch);
	}
	Told told;
	told.admission = Admission{ epoch + 1, in->request };
	told.collected = t->collected;
	std::vector<char> bytes = std::move(in->bytes);
	in.reset();
	net.log(std::format("node {}: request {} into lane {} (epoch {})", id, told.request().str(), free->k, epoch + 1));
	tell(*free, told);
	put(*free, request_name(told.request()), std::move(bytes));
	counts_.admissions++;
	for (int32_t x = 0; x < layout.N; x++)
		if (x != id)
			role_->poll_now.insert(x);
	role_->poll_now.insert(told.request().requester);
	return true;
}

// the nodes not on their home, of the stages node x is near: a few at a time, in turn
std::vector<Guest> Node::guests_for(int32_t x) const
{
	const Entry *e = ev.fresh_entry(x, now);
	const int gx = e && e->self.shard >= 0 ? layout.stage(e->self.shard) : -1;
	std::vector<Guest> all;
	for (const auto &[q, xs] : guests) {
		const int g = layout.stage(q);
		if (gx < 0 || std::abs(g - gx) <= 1 || g == graph.LAST() || gx == graph.LAST())
			for (int32_t y : xs)
				all.push_back(Guest{ y, q });
	}
	std::vector<Guest> out;
	for (size_t k = 0; k < all.size() && out.size() < 8; k++)
		out.push_back(all[(k + role_->poll_at / (uint32_t)layout.N) % all.size()]);
	return out;
}

}	// namespace protocol
