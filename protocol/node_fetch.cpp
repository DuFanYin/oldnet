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
	want_copies(l, out);	// the checkpoints of other shards it keeps (node_copies.cpp)
	if (!on_shard() || loaded_ != shard_)
		return out;
	const int g = stage();
	const int32_t lo = kept_after(told, l.terms.retention_steps);	// the values of steps up to here are kept no more
	if (const KvCacheChoice t = kv_cache_to_take(l); t.current)		// TakeStart, CatchUp
		out.push_back(Want{ packed_name(request, shard_, NONE, -1) });
	else if (t.step >= 0 && !snapshot_held(l, shard_, t.step) && !stores(l, shard_, t.step))
		out.push_back(Want{ snapshot_name(request, shard_, t.step, -1) });
	if (work.cache == NONE)
		return out;
	// the all-reduces of the step it computes (Graph::recipe), the one it waits at and those ahead of it: each part is
	// given once it is made, and the handoff of the stage before was on its way before the step began
	if (work.step && work.step->i > lo)
		for (const Round &a : recipe(l, work.step->i).rounds)
			want_round(l, out, a);
	// what its next steps take of the stage before: what each begins with, the handoff that stage ends it with, its rows
	for (int32_t i = work.cache + 1; i <= work.cache + steps_asked_ahead && i < run.steps.L() && i <= told.watermark + l.terms.steps_in_flight; i++) {
		if (i <= lo || (work.step && work.step->i >= i))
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
	for (Lane &l : lanes_)
		if (l.run)
			ask_for(l.run->in, wants(l), &l, out);
	if (role_ && role_->intake && !role_->intake->values.get(request_name(role_->intake->request)))
		ask_for(role_->intake->fetch, { Want{ request_name(role_->intake->request) } }, nullptr, out);
	for (auto &[x, d] : out)
		send(x, std::move(d));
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
{
	std::erase_if(f.asked, [&](const auto &kv) { return std::none_of(ws.begin(), ws.end(), [&](const Want &w) { return w.name == kv.first; }); });
	std::erase_if(f.coming, [&](const auto &kv) { return !f.asked.count(asked_as(kv.first)); });
	auto datagram_to = [&](int32_t x) -> Datagram & {
		auto [it, first] = out.try_emplace(x);
		if (first || header_size(it->second) + ask_bytes > datagram_bytes) {
			if (!first)
				send(x, std::move(it->second));
			it->second = head_to(x, l ? l->k : -1, header_most);
			it->second.asking = true;
		}
		return it->second;
	};
	for (const Want &w : ws) {
		Asked &a = f.asked[w.name];
		if (a.lacked_since == 0)
			a.lacked_since = now;
		if (a.at != 0 && now - a.at < ms_ns(set.ask_again_ms))
		if (a.at != 0 && now - a.at < times.ask_again(ev.link(a.to))) {
			continue;
		const int32_t own = on_shard() ? graph.counterpart(w.name, shard_, id) : -1;
		const std::vector<int32_t> xs = candidates(w, l);
		int32_t x = giver(w, xs, a.to, l, own);
		const bool taken = x >= 0;	// of a node that gives it
		if (!taken)
			x = maker_to_ask(w, xs, a.to, l, own);
		if (x < 0)
			x = ev.next_to_ask(xs, now, place(), w.hint, ev.ask_again);
		a.at = now;	// asked; or no one to ask now: looked at again a while after
		if (x < 0)
			continue;
		// its counterpart, while another is asked (it did not answer) and it says nothing of the lane: asked about
		// itself when it is time, so that once it is heard again the next value is asked of it
		if (own >= 0 && own != x && ev.ask_due(own, now) && !(ev.answering_entry(own, now) && (!l || ev.fresh_said(own, l->k, now))))
			datagram_to(own);
			if (taken || now - std::max(a.lacked_since, a.probed_at) < times.poll)
		// a snapshot comes of one node: its pieces of another go (a node's packing is its own)
		Name name = w.name;
		auto slot = f.coming.find(name);
		if (name.kind == Kind::snapshot) {
			name.by = x;
			std::erase_if(f.coming, [&](const auto &kv) { return kv.first.by != x && asked_as(kv.first) == w.name; });
			slot = std::find_if(f.coming.begin(), f.coming.end(), [&](const auto &kv) { return asked_as(kv.first) == w.name; });
			if (slot != f.coming.end())
				name = slot->first;	// packed as its KV cache was: of the step it came with
		}
		if (a.said != 0 && slot == f.coming.end() && heard >= a.said && heard + times.poll > now && !(a.late_at != 0 && now >= a.late_at) &&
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
	if (a == asked.end() || p.off % piece_bytes != 0 || (p.total > 0 && p.off >= p.total))
		return false;
	if (p.name.kind == Kind::snapshot) {
		if (p.name.by != a->second.to)
			return false;
		std::erase_if(coming, [&](const auto &kv) { return kv.first != p.name && asked_as(kv.first) == a->first; });
	}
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
