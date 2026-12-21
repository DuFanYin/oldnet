// A node's datagrams: what it hears, what it answers, what it asks for, and, holding the coordinator's role, its polls
// and its decisions.
#include <algorithm>
#include <cstdlib>
#include <format>

#include "protocol/node.h"
#include "protocol/rules.h"

namespace protocol {

namespace {

constexpr size_t ask_bytes = 24;	// an ask in a datagram: its name, offset and length

}	// namespace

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
		run.heard_by_others = others_hear();
		if (run.role)
			decide();
		else
			probe();
	}
	if (run.role)
		coordinate();
	settle();
}

// ---- what comes in

void Node::hear(Datagram &&d)
{
	// the requester's word to the node it takes as the request's coordinator: asking, with nothing asked
	const bool chosen = layout.is_requester(d.from) && d.asking && d.asks.empty();
	if (d.told.request > told_.request) {	// a new request: what was of the one before goes
		told_.join(d.told);
		new_request(chosen);
	} else {
		told_.join(d.told);
		if (chosen && d.told.request == told_.request && run.request)
			run.told_at = 0;
	}
	const bool newer = d.from != id && ev.heard(d, now);
	if (newer && layout.is_node(d.from))
		note_shard(d.from, d.rec.shard, d.rec.role);
	if (layout.is_node(d.from) && d.from != id && told_.request != 0) {
		if (d.rec.role && d.rec.request == told_.request) {
			run.coordinators[d.from] = d.wish;
			for (const Guest &g : d.guests)
				note_shard(g.node, g.shard, false);
		} else if (newer)
			run.coordinators.erase(d.from);
	}
	if (d.piece)
		take(std::move(*d.piece));
	if (d.asking || !d.asks.empty())
		answer(d);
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

// a piece of a value it asked for and lacks: once every piece came, the value is put
void Node::take(Piece &&p)
{
	Name key = p.name;
	if (key.kind == Kind::snapshot)
		key.by = -1;	// asked of any node's packing
	counts_.pieces_in++;
	auto a = asked.find(key);
	if (a == asked.end() || held(p.name) || p.off % piece_bytes != 0 || (p.total > 0 && p.off >= p.total)) {
		counts_.pieces_unused++;
		return;
	}
	const uint32_t pieces = p.total == 0 ? 1 : (p.total + piece_bytes - 1) / piece_bytes;
	Slot &s = coming[p.name];
	if (s.have.empty() || s.total != p.total)
		s = Slot{ p.total, std::vector<char>(p.total), std::vector<bool>(pieces), pieces };
	const uint32_t k = p.off / piece_bytes;
	if (p.bytes.size() != std::min(piece_bytes, p.total - p.off) || s.have[k]) {
		counts_.pieces_unused++;
		return;
	}
	std::copy(p.bytes.begin(), p.bytes.end(), s.bytes.begin() + p.off);
	s.have[k] = true;
	if (--s.missing == 0) {
		std::vector<char> b = std::move(s.bytes);
		coming.erase(p.name);
		asked.erase(a);
		put(p.name, std::move(b));
		return;
	}
	a->second.at = now;	// it comes: asked again only once none has come for a while
	a->second.quiet = 0;
	// the window asked came half: the rest and as much again asked at once (what is on its way is not given again)
	const uint32_t from = a->second.off / piece_bytes;
	const uint32_t to = std::min<uint32_t>(pieces, (uint32_t)(((uint64_t)a->second.off + a->second.len + piece_bytes - 1) / piece_bytes));
	if (std::all_of(s.have.begin() + from, s.have.begin() + std::max(from, from + (to - std::min(from, to) + 1) / 2), [](bool h) { return h; }))
		a->second.at = 0;
}

// each ask: given, or answered once it has it; the asker is answered at once that it was heard (what it gives waits for
// its link up)
void Node::answer(const Datagram &d)
{
	for (const Ask &a : d.asks) {
		const std::vector<char> *b = held(a.name);
		const std::optional<std::vector<char>> cut = b ? std::nullopt : slice_held(a.name);
		if (cut)
			b = &*cut;
		if (!b) {
			make_for(a.name, d.from);
			awaited[a.name][d.from] = Awaited{ a.off, a.len, now, d.echo.t };
			continue;
		}
		if (auto it = served.find(a.name); it != served.end())
			it->second.used = now;
		give(d.from, a, *b, d.echo.t);
	}
	if (d.asking)
		send(d.from, head_to(d.from));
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
		Datagram d = head_to(q.to);
		const std::pair<int32_t, Name> key{ q.to, q.piece.name };
		const uint32_t off = q.piece.off;
		d.piece = std::move(q.piece);
		const uint64_t stamp = send(q.to, std::move(d));
		gave[key][off] = Gave{ stamp, link_free };
	}
}

void Node::make_for(const Name &n, int32_t from)
{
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
	case Kind::snapshot: can = n.by == id && checkpoints.count({ told_.request, n.at, n.step }); break;
	case Kind::weights: can = stored_shards.count(n.at) > 0; break;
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

Datagram Node::head_to(int32_t to) const
{
	Datagram d;
	d.from = id;
	d.echo = ev.echo_for(to);
	d.told = told_;
	d.rec = rec_;
	if (run.role)
		if (auto w = run.wishes.find(to); w != run.wishes.end())
			d.wish = w->second;
	return d;
}

// ---- what it asks for

void Node::want(std::vector<Want> &out, const Name &n, int32_t hint) const
{
	if (!held(n))
		out.push_back(Want{ n, hint });
}

// the parts of a sum (or of a sum's slice) it lacks, while each comes or will: held, or asked of a node that heard an ask
// of it and holds or makes it (it answers once it has it; one past the step keeps no part but the handoff's); else the
// sum, of a node known to hold it
void Node::want_sum(std::vector<Want> &out, const Name &sum, const std::vector<Name> &parts) const
{
	if (held(sum))
		return;
	bool coming_all = true;
	for (const Name &n : parts) {
		const auto a = asked.find(n);
		coming_all = coming_all && (held(n) || (a != asked.end() && sticks(n, a->second)));
	}
	if (!coming_all)
		for (int32_t x : graph.candidates(sum, guests, told_.requester))
			if (const Entry *e = x == id ? nullptr : ev.fresh_entry(x, now); e && holds(x, *e, sum)) {
				out.push_back(Want{ sum });
				return;
			}
	for (const Name &n : parts)
		want(out, n);
}

// an all-reduce of stage sg's parts it takes part in: whole, the sum or every other shard's part; in slices (r: its
// rank), the sum's slice r or slice r of every other shard's part, and the sum's other slices
void Node::want_round(std::vector<Want> &out, int sg, uint8_t j, int32_t i) const
{
	const Name sum = sum_name(sg, j, i);
	if (held(sum))
		return;
	const bool s = sliced(sg, j, i);
	const int r = layout.rank(shard_);
	std::vector<Name> parts;
	for (int32_t q : graph.shards_of(sg))
		if (q != shard_)
			parts.push_back(s ? slice_name(part_name(q, j, i), r) : part_name(q, j, i));
	if (!s) {
		want_sum(out, sum, parts);
		return;
	}
	want_sum(out, slice_name(sum, r), parts);
	for (int k = 0; k < layout.P; k++)
		if (k != r)
			want(out, slice_name(sum, k));
}

std::vector<Node::Want> Node::wants() const
{
	std::vector<Want> out;
	if (pulled)	// its shard's weights, two ranges at a time
		for (int32_t r = 0, n = 0; r < pulled->ranges && n < 2; r++)
			if (!pulled->written.count(r) && !pulled->writing.count(r)) {
				want(out, weights_name(pulled->q, r));
				n++;
			}
	if (told_.request == 0 || told_.done)
		return out;
	if (!run.req) {
		want(out, request_name());
		return out;
	}
	for (const auto &[n, s] : served) {	// what it was asked to make: what it is made of, likely of who asked
		if (s.made || s.making)
			continue;
		if (n.kind == Kind::part)
			want(out, handed_name(graph.LAST(), n.step), s.from);
		else if (n.kind == Kind::rows) {
			std::vector<int32_t> tokens, missing;
			rows_tokens(n.at, n.step, tokens, &missing);
			for (int32_t j : missing)
				want(out, token_name(j), s.from);
		}
	}
	if (!on_shard() || loaded_ != shard_)
		return out;
	const int g = stage();
	const int32_t start = told_.attempt.start;
	if (work.cache == NONE) {	// TakeStart
		if (start >= 0 && !snapshot_held(shard_, start) && !checkpoints.count({ told_.request, shard_, start }))
			out.push_back(Want{ snapshot_name(shard_, start, -1) });
		return out;
	}
	if (const int32_t c = catch_up_target(); c != NONE && !snapshot_held(shard_, c) && !checkpoints.count({ told_.request, shard_, c }))
		out.push_back(Want{ snapshot_name(shard_, c, -1) });
	// the step's all-reduces, the one it waits at and those ahead of it: each part is given once it is made
	if (work.step && graph.shards_of(g).size() > 1) {
		const int32_t i = work.step->i;
		if (work.step->waiting == handoff_round)
			want_round(out, g - 1, handoff_round, i);
		for (uint8_t j = 0; j < (uint8_t)cmp.allreduce_bytes(g).size(); j++)
			want_round(out, g, j, i);
		if (layout.last_stage(shard_) && run.steps.final(i) && !held(sum_name(g, head_round, i))) {
			if (!held(part_name(shard_, head_round, i)))
				for (int32_t q : layout.head_served(shard_))
					want(out, part_name(q, head_round, i));
			want_round(out, g, head_round, i);
		}
	}
	// the inputs of its next steps
	for (int32_t i = work.cache + 1; i <= work.cache + 2 && i < run.steps.L() && i <= told_.watermark + set.steps_in_flight; i++) {
		if (i <= told_.watermark - set.retention_steps || (work.step && work.step->i >= i))
			continue;
		if (g == 0) {
			if (i >= run.steps.M() && !run.tokens.count(i - 1))
				want(out, token_name(i - 1));
		} else {
			want(out, handed_name(g - 1, i));
			if (graph.hands_off(g - 1))
				want_round(out, g - 1, handoff_round, i);
		}
		if (graph.takes_rows(id, g))
			want(out, rows_name(g, i));
	}
	return out;
}

// whom to ask (Evidence::whom_to_ask): of the value's candidates, and of a node's checkpoint the nodes whose storage
// holds it; the requester once it was heard (its address comes with what it sends). Of several alike, by its place
// among its stage's nodes (place), turning with each try
int32_t Node::target(const Want &w, uint32_t tries) const
{
	const Name &n = w.name;
	auto addressed = [&](int32_t x) { return x >= 0 && x != id && (layout.is_node(x) || ev.heard_of(x)); };
	std::vector<int32_t> xs;
	if (n.kind == Kind::snapshot) {	// of a node whose storage holds it: its pieces come of the one asked first
		for (auto it = coming.lower_bound(snapshot_name(n.at, n.step, INT32_MIN));
		     it != coming.end() && it->first.kind == Kind::snapshot && it->first.at == n.at && it->first.step == n.step; ++it)
			if (addressed(it->first.by) && !ev.absent(it->first.by, now))
				return it->first.by;
		auto stores = [&](int32_t, const Entry &e) {
			return e.rec.request == told_.request &&
			       std::find(e.rec.stored.begin(), e.rec.stored.end(), std::pair<int32_t, int32_t>{ n.at, n.step }) != e.rec.stored.end();
		};
		xs = graph.nodes_on(n.at, guests);
		for (const auto &[x, e] : ev.seen)
			if (layout.is_node(x) && ev.fresh(x, now) && stores(x, e))
				xs.push_back(x);
		std::erase_if(xs, [&](int32_t x) { return !addressed(x); });
		return ev.whom_to_ask(xs, now, stores, [](int32_t, const Entry &) { return false; }, tries + place());
	}
	if (w.hint >= 0 && tries % 2 == 0 && addressed(w.hint) && !ev.absent(w.hint, now))
		return w.hint;
	xs = graph.candidates(n, guests, told_.requester);
	if (n.kind == Kind::request)	// any node that says it has it (once had, it has it: what it said first will do)
		for (const auto &[x, e] : ev.seen)
			if (layout.is_node(x) && e.rec.request == told_.request && e.rec.prompt)
				xs.push_back(x);
	std::erase_if(xs, [&](int32_t x) { return !addressed(x); });
	return ev.whom_to_ask(
		xs, now, [&](int32_t x, const Entry &e) { return holds(x, e, n); },
		[&](int32_t x, const Entry &e) { return layout.is_node(x) && graph.makes(x, e.rec, told_, n); }, tries + place());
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

bool Node::sticks(const Name &n, const Asked &a) const
{
	if (a.to < 0 || n.kind == Kind::snapshot)
		return false;
	const auto it = ev.seen.find(a.to);
	if (it == ev.seen.end() || it->second.echo < a.since || !ev.fresh(a.to, now))
		return false;
	if (holds(a.to, it->second, n))
		return true;
	if (!layout.is_node(a.to) || !graph.makes(a.to, it->second.rec, told_, n))
		return false;
	for (int32_t x : graph.candidates(n, guests, told_.requester))
		if (x >= 0 && x != id && x != a.to)
			if (const Entry *e = ev.fresh_entry(x, now); e && holds(x, *e, n))
				return false;
	return true;
}

bool Node::holds(int32_t x, const Entry &e, const Name &n) const
{
	if (layout.is_node(x))
		return graph.holds(x, e.rec, told_, set.retention_steps, n);
	return layout.is_requester(x) && e.told.request == told_.request &&
	       (n.kind == Kind::request || (n.kind == Kind::token && n.step < e.told.collected));
}

// each value it lacks and has not asked for lately, of one node; the asks to a node go together
void Node::ask()
{
	const std::vector<Want> ws = wants();
	std::erase_if(asked, [&](const auto &kv) { return std::none_of(ws.begin(), ws.end(), [&](const Want &w) { return w.name == kv.first; }); });
	std::map<int32_t, Datagram> out;
	for (const Want &w : ws) {
		Asked &a = asked[w.name];
		// the node asked last, while it heard an ask of it and has what is asked, or makes it and no node is known to
		// have it (it answers once it has it): asked again a while after, what it gives lost; else the next that may,
		// each waiting twice as long as the one before while none answers
		const bool stick = sticks(w.name, a);
		if (a.at != 0 && now - a.at < (ms_ns(set.ask_again_ms) << (stick ? 0 : std::min<uint32_t>(a.quiet > 0 ? a.quiet - 1 : 0, 5))))
			continue;
		int32_t x = a.to;
		if (!stick) {
			x = target(w, a.tries);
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
		if (auto s = coming.find(name); s != coming.end()) {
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
				it->second = head_to(x);
				it->second.asking = true;
			}
			it->second.asks.push_back(g);
		}
	}
	for (auto &[x, d] : out)
		send(x, std::move(d));
}

// at each poll period: a node of its shard; a coordinator it has not heard of lately; with no coordinator believed, the
// nodes before it in the order
void Node::probe()
{
	std::vector<int32_t> peers;
	if (shard_ >= 0)
		for (int32_t x : graph.nodes_on(shard_, guests))
			if (x != id)
				peers.push_back(x);
	auto ask_of = [&](int32_t x) {
		Datagram d = head_to(x);
		d.asking = true;
		send(x, std::move(d));
	};
	if (!peers.empty())
		ask_of(peers[probe_turn++ % peers.size()]);
	if (!run.req || told_.done)
		return;
	for (const auto &[x, w] : run.coordinators)	// a coordinator gone quiet: asked, to be heard again or found absent
		if (x != id && !ev.fresh(x, now) && !ev.absent(x, now))
			ask_of(x);
	if (coordinator() < 0)
		for (int32_t x : preds())
			if (!ev.fresh(x, now))
				ask_of(x);
}

// ---- the coordinator's role

void Node::poll(int32_t x)
{
	Datagram d = head_to(x);
	d.asking = true;
	d.guests = guests_for(x);
	send(x, std::move(d));
}

// every node asked once each half timeout, a few at a time (all at once as it takes the role): a tick's share of a
// period's polls
void Node::coordinate()
{
	const uint64_t every = std::max<uint64_t>(1, ev.timeout / 2 / (uint64_t)layout.N);
	int k = 0;
	for (; run.poll_time + every <= now && k < layout.N; k++) {
		run.poll_time += every;
		const int32_t x = (int32_t)(run.poll_at++ % (uint32_t)layout.N);
		if (x != id)
			poll(x);
	}
	if (k == layout.N)
		run.poll_time = now;
}

std::vector<std::pair<int32_t, Record>> Node::believed() const
{
	std::vector<std::pair<int32_t, Record>> out;
	out.emplace_back(id, rec_);
	for (const auto &[x, e] : ev.seen)
		if (layout.is_node(x) && x != id && ev.fresh(x, now))
			out.emplace_back(x, of_request(e.rec, told_.request));
	return out;
}

// Advance, the low watermark; once every node is heard or absent, Recompute and Assign. The request done, the role goes
// once every node not absent says it is told so (its polls tell them)
void Node::decide()
{
	if (!run.req)
		return;
	if (told_.done) {
		for (int32_t x = 0; x < layout.N; x++) {
			if (x == id || ev.absent(x, now))
				continue;
			const Entry *e = ev.fresh_entry(x, now);
			if (!e || (e->told.request == told_.request && !e->told.done))
				return;
		}
		run.role = false;
		return;
	}
	View v(graph, run.steps, told_, set.retention_steps, believed());
	if (const auto c = v.advance(); c && *c > told_.completed) {
		net.log(std::format("node {}: request {}: checkpoint {} completed", id, told_.request, *c));
		told_.completed = *c;
	}
	told_.watermark = std::max(told_.watermark, v.lowest());
	for (int32_t x = 0; x < layout.N; x++)
		if (x != id && !ev.fresh(x, now) && !ev.absent(x, now))
			return;
	for (int32_t q = 0; q < layout.S; q++)
		if (v.stalled(q)) {
			const Attempt a{ told_.attempt.number + 1, v.new_start() };
			net.log(std::format("node {}: request {}: shard {} stalled: attempt {} from {}", id, told_.request, q, a.number, a.start));
			told_.attempt = a;
			told_.watermark = a.start;
			counts_.recomputations++;
			for (int32_t x = 0; x < layout.N; x++)	// told at once
				if (x != id)
					poll(x);
			return;
		}
	// a shard no node serves: a node that can be spared, of a shard served by two, the storage of which holds it if one
	// does. A node wished onto a shard before serves it already, while its shard keeps another node and it has not said
	// it is there (what it says comes after the wish; whether it can be spared turns as its shard follows an attempt)
	std::map<int32_t, int32_t> wishes;
	std::vector<size_t> serving((size_t)layout.S);
	for (int32_t q = 0; q < layout.S; q++)
		serving[(size_t)q] = v.serving(q).size();
	for (const auto &[x, q] : run.wishes)
		for (const auto &[y, r] : v.believed)
			if (y == x && r.request == told_.request && !r.role && r.shard >= 0 && r.shard != q && serving[(size_t)r.shard] >= 2) {
				wishes[x] = q;
				serving[(size_t)r.shard]--;
				serving[(size_t)q]++;
			}
	for (int32_t q = 0; q < layout.S; q++) {
		if (serving[(size_t)q] > 0)
			continue;
		const std::pair<int32_t, Record> *best = nullptr;
		bool best_stores = false;
		for (const auto &b : v.believed) {
			const auto &[x, r] = b;
			if (x == id || r.request != told_.request || r.role || !r.spare || r.shard < 0 || serving[(size_t)r.shard] < 2 || wishes.count(x))
				continue;
			const bool stores = x < (int32_t)layout.stores.size() && layout.stores[(size_t)x].count(q);
			if (!best || (stores && !best_stores)) {
				best = &b;
				best_stores = stores;
			}
		}
		if (best) {
			wishes[best->first] = q;
			serving[(size_t)best->second.shard]--;
			serving[(size_t)q]++;
		}
	}
	const std::map<int32_t, int32_t> before = std::move(run.wishes);
	run.wishes = std::move(wishes);
	for (const auto &[x, q] : run.wishes)	// told at once
		if (auto it = before.find(x); it == before.end() || it->second != q) {
			net.log(std::format("node {}: request {}: node {} to shard {}", id, told_.request, x, q));
			poll(x);
		}
}

// the nodes not on their home, of the stages node x is near: a few at a time, in turn
std::vector<Guest> Node::guests_for(int32_t x) const
{
	const Entry *e = ev.fresh_entry(x, now);
	const int gx = e && e->rec.shard >= 0 ? layout.stage(e->rec.shard) : -1;
	std::vector<Guest> all;
	for (const auto &[q, xs] : guests) {
		const int g = layout.stage(q);
		if (gx < 0 || std::abs(g - gx) <= 1 || g == graph.LAST() || gx == graph.LAST())
			for (int32_t y : xs)
				all.push_back(Guest{ y, q });
	}
	std::vector<Guest> out;
	for (size_t k = 0; k < all.size() && out.size() < 8; k++)
		out.push_back(all[(k + run.poll_at / (uint32_t)layout.N) % all.size()]);
	return out;
}

}	// namespace protocol
