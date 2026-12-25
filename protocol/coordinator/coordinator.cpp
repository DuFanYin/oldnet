#include <algorithm>
#include <cstdlib>
#include <format>

#include "protocol/coordinator/coordinator.h"

namespace protocol {

Coordinator::Coordinator(int32_t id, const Self &self, const Layout &layout, const Terms &terms, const Evidence &ev, const Graph &graph, NodeNetwork &net,
	   uint64_t now)
	: id(id), self(self), layout(layout), terms(terms), ev(ev), graph(graph), net(net), stall((size_t)terms.lanes), poll_at((uint32_t)id), poll_time(now)
{
	tell_all();
}

void Coordinator::tell_all()
{
	for (int32_t x = 0; x < layout.N; x++)
		if (x != id)
			poll_now.insert(x);
}

// of the nodes by shard that `by_shard` lists, those of the stages node x is near: a few at a time, in turn
std::vector<Guest> Coordinator::near(int32_t x, const std::map<int32_t, std::set<int32_t>> &by_shard, uint64_t now) const
{
	const Entry *e = ev.fresh_entry(x, now);
	const int gx = e && e->self.shard >= 0 ? layout.stage(e->self.shard) : -1;
	std::vector<Guest> all;
	for (const auto &[q, xs] : by_shard) {
		const int g = layout.stage(q);
		if (gx < 0 || std::abs(g - gx) <= 1 || g == graph.LAST() || gx == graph.LAST())
			for (int32_t y : xs)
				all.push_back(Guest{ y, q });
	}
	std::vector<Guest> out;
	for (size_t k = 0; k < all.size() && out.size() < 8; k++)
		out.push_back(all[(k + poll_at / (uint32_t)layout.N) % all.size()]);
	return out;
}

std::vector<Guest> Coordinator::storing_for(int32_t x, uint64_t now) const
{
	const auto w = wishes.find(x);
	const Entry *e = ev.fresh_entry(x, now);
	const int32_t q = w != wishes.end() ? w->second : e ? e->self.shard : -1;
	std::vector<Guest> all, out;
	for (int32_t y : graph.storing_besides(q))
		if (y != x && !graph.listed_on(y, q))
			all.push_back(Guest{ y, q });
	for (size_t k = 0; k < all.size() && out.size() < 8; k++)
		out.push_back(all[(k + poll_at / (uint32_t)layout.N) % all.size()]);
	return out;
}

bool Coordinator::feasible(uint64_t now) const
{
	size_t nodes = 0;
	std::vector<bool> weights((size_t)layout.S), tables((size_t)layout.G);
	auto stores = [&](int32_t x, const Self &s) {
		for (int32_t q : layout.stored(x, s.storage))
			if (q < layout.S)
				weights[(size_t)q] = true;
		for (int g : layout.table_stages)
			if (g < layout.G && layout.holds_tables(x, s.storage, g))
				tables[(size_t)g] = true;
	};
	stores(id, self);
	for (const auto &[x, e] : ev.seen)
		if (layout.is_node(x) && x != id && ev.fresh(x, now)) {
			nodes++;
			stores(x, e.self);
		}
	return nodes >= (size_t)layout.S && std::find(weights.begin(), weights.end(), false) == weights.end() &&
	       std::all_of(layout.table_stages.begin(), layout.table_stages.end(), [&](int g) { return g >= layout.G || tables[(size_t)g]; });
}

// Advance: the checkpoint being completed is completed once every shard's storage holds it and, where copies are kept off
// a shard, such a storage too (View::Checkpoints). With none being completed, or one some shard's storage holds no more,
// the latest that every shard's storage holds is the one: no earlier than the one before, and completed at once where no
// copies are kept of it. So the copies are all of one checkpoint, however long one takes
Coordinator::Decided Coordinator::decide_on(int lane, Told &told, const LaneRecord &own, const RequestSteps &steps, int K, uint64_t now, uint64_t stamp)
{
	Decided d;
	std::vector<Believed> believed;
	believed.push_back(Believed{ id, &self, &own });
	for (const auto &[x, e] : ev.seen)
		if (const LaneRecord *r = layout.is_node(x) && x != id && ev.fresh(x, now) ? ev.fresh_record(x, lane, told.admission, now) : nullptr)
			believed.push_back(Believed{ x, &e.self, r });
	const bool settled = ev.settled_on(lane, id, now);
	View v(graph, steps, told, K, std::move(believed));
	const View::Checkpoints stored = v.checkpoints(terms.checkpoint_copies);
	for (int k = 0; k < 2; k++) {
		if (told.completing > told.completed && stored.complete(told.completing)) {
			net.log(std::format("node {}: request {}: checkpoint {} completed", id, told.request().str(), told.completing));
			told.completed = told.completing;
			d.checkpoints_completed++;
		}
		if (told.completing > told.completed && stored.of_every_shard(told.completing))
			break;
		const std::optional<int32_t> next = stored.latest(std::max(told.completed, told.completing));
		if (!next)
			break;
		told.completing = *next;
	}
	told.watermark = std::max(told.watermark, v.lowest());
	if (!settled || !feasible(now) || (terms.attempts_most >= 0 && (int64_t)told.attempt.number >= terms.attempts_most))
		return d;
	// Recompute: a shard is stalled, every node believed on it saying itself that it is stuck in this attempt
	int32_t stalled = -1;
	for (int32_t q = 0; q < layout.S && stalled < 0; q++)
		if (v.stalled(q))
			stalled = q;
	Seen &seen = stall[(size_t)lane];
	if (stalled < 0) {
		seen = Seen{};
		return d;
	}
	if (seen.stamp == 0 || seen.in != told.attempt) {	// seen now: every node is asked what its storage holds
		seen = Seen{ told.attempt, stamp };
		tell_all();
		return d;
	}
	if (!ev.settled_since(lane, id, now, seen.stamp))
		return d;
	seen = Seen{};
	const Attempt a{ told.attempt.number + 1, v.new_start() };
	net.log(std::format("node {}: request {}: shard {} stalled: attempt {} from {}", id, told.request().str(), stalled, a.number, a.start));
	told.attempt = a;
	told.watermark = a.start;
	d.recomputations++;
	tell_all();
	return d;
}

// The wishes follow from what the nodes say now, each time, and from nothing it wished before: a shard no fresh node
// says it is on is given the first node, in the nodes' order, that says it can be spared and whose shard keeps
// another (one whose storage holds the shard before one that would pull it). So a node wished onto a shard that has not
// gone (it cannot be spared after all, or is heard no more) is wished there no longer, and the next is. A wish stands
// with the node only as long as the coordinator says it again (every datagram of its says the wish, or none)
void Coordinator::assign(uint64_t now)
{
	if (!ev.settled(id, now) || !feasible(now))
		return;
	std::map<int32_t, const Self *> on;	// the nodes on shards
	std::vector<size_t> serving((size_t)layout.S);
	for (const auto &[x, e] : ev.seen)
		if (layout.is_node(x) && x != id && ev.fresh(x, now) && !e.self.role && e.self.shard >= 0 && e.self.shard < layout.S) {
			on[x] = &e.self;
			serving[(size_t)e.self.shard]++;
		}
	std::map<int32_t, int32_t> next;
	auto wish = [&](int32_t x, int32_t q) {
		next[x] = q;
		serving[(size_t)on.at(x)->shard]--;
		serving[(size_t)q]++;
	};
	for (int32_t q = 0; q < layout.S; q++) {
		if (serving[(size_t)q] > 0)
			continue;
		int32_t best = -1;
		bool best_stores = false;
		for (const auto &[x, s] : on) {
			if (!s->spare || serving[(size_t)s->shard] < 2 || next.count(x))
				continue;
			const bool stores = layout.stores_weights(x, s->storage, q);
			if (best < 0 || (stores && !best_stores)) {
				best = x;
				best_stores = stores;
			}
		}
		if (best >= 0)
			wish(best, q);
	}
	const std::map<int32_t, int32_t> before = std::move(wishes);
	wishes = std::move(next);
	for (const auto &[x, q] : wishes)	// told at once
		if (auto it = before.find(x); it == before.end() || it->second != q) {
			net.log(std::format("node {}: node {} to shard {}", id, x, q));
			poll_now.insert(x);
		}
	for (const auto &[x, q] : before)	// ... and so is a node it would have elsewhere no more: it does not go by what it was told before
		if (!wishes.count(x)) {
			net.log(std::format("node {}: node {} to stay", id, x));
			poll_now.insert(x);
		}
}

const Told *Coordinator::waiting(int32_t x, const std::vector<const Told *> &lanes, uint64_t now) const
{
	const auto e = ev.seen.find(x);
	const Told *t = e == ev.seen.end() || e->second.said.empty() || ev.absent(x, now) ? nullptr : &e->second.said.front().told;
	if (!t || t->request().requester != x || t->done)
		return nullptr;
	return std::any_of(lanes.begin(), lanes.end(), [&](const Told *l) { return l->admission.epoch != 0 && l->request() == t->request(); }) ? nullptr : t;
}

// A lane is free that no request was in or whose request is done; with none, one whose requester is absent (the request
// is of no use to anyone, and is left to go on until another needs its lane). -1: none is
int Coordinator::free_lane(const std::vector<const Told *> &lanes, uint64_t now) const
{
	auto free = std::find_if(lanes.begin(), lanes.end(), [&](const Told *l) { return !l->live(); });
	if (free == lanes.end())
		free = std::find_if(lanes.begin(), lanes.end(), [&](const Told *l) { return ev.absent(l->request().requester, now); });
	return free == lanes.end() ? -1 : (int)(free - lanes.begin());
}

// One at a time, of the requesters that wait each in its turn, and only while a lane is free. The request itself comes in
// before it is admitted: from its admission on the coordinator has what it decides of
bool Coordinator::take_in(const std::vector<const Told *> &lanes, uint64_t now)
{
	const bool free = free_lane(lanes, now) >= 0;
	if (intake) {
		const Told *t = waiting(intake->request.requester, lanes, now);
		if (free && t && t->request() == intake->request)
			return false;
		intake.reset();
		return true;
	}
	if (!free)
		return false;
	int32_t next = -1;	// the first after the last one's, else the first
	for (auto it = ev.seen.lower_bound(layout.N); it != ev.seen.end(); ++it)
		if (waiting(it->first, lanes, now) && (next < 0 || (next <= turn && it->first > turn)))
			next = it->first;
	if (next < 0)
		return false;
	turn = next;
	intake.emplace(terms.request.retention_steps).request = waiting(next, lanes, now)->request();
	return true;
}

// It admits once it has heard every node, of every lane, or takes it as absent: no node it believes was told of a later
// admission than it was; and what the requester said last, as evidence, is that it waits
std::optional<Coordinator::Admitted> Coordinator::admit(const std::vector<const Told *> &lanes, uint64_t now)
{
	if (take_in(lanes, now) || !intake)	// (what it took in before may wait no more by now)
		return std::nullopt;
	const RequestId request = intake->request;
	const std::vector<char> *whole = intake->values.get(request_name(request));
	if (!whole || !ev.fresh_said(request.requester, 0, now) || !feasible(now))
		return std::nullopt;
	uint32_t epoch = 0;
	for (size_t k = 0; k < lanes.size(); k++) {
		if (!ev.settled_on((int)k, id, now))
			return std::nullopt;
		epoch = std::max(epoch, lanes[k]->admission.epoch);
	}
	Admitted a;
	a.lane = free_lane(lanes, now);
	a.told.admission = Admission{ epoch + 1, request };
	a.told.collected = waiting(request.requester, lanes, now)->collected;
	a.request = *whole;
	intake.reset();
	net.log(std::format("node {}: request {} into lane {} (epoch {})", id, request.str(), a.lane, epoch + 1));
	tell_all();
	poll_now.insert(request.requester);
	return a;
}

void Coordinator::find_over(const std::vector<const Told *> &lanes, uint64_t now)
{
	over.clear();
	for (auto it = ev.seen.lower_bound(layout.N); it != ev.seen.end(); ++it)
		if (const Heard *h = ev.fresh_said(it->first, 0, now); h && h->told.done) {
			const RequestId r = h->told.request();
			if (std::none_of(lanes.begin(), lanes.end(), [&](const Told *l) { return l->live() && l->request() == r; }) &&
			    ev.settled_over(r, (int)lanes.size(), id, now))
				over.insert(r);
		}
}

Datagram Coordinator::tells(Sender &sender, int32_t x, int first, uint64_t now) const
{
	std::vector<Guest> gs = guests_for(x, now), hs = holders_for(x, now), ss = layout.is_node(x) ? storing_for(x, now) : std::vector<Guest>{};
	for (size_t k = 0; k < sender.lanes.size(); k++)	// a requester's: the lane its request is in
		if (first < 0 && sender.lanes[k].told->request().requester == x)
			first = (int)k;
	Datagram d = sender.head(x, first, datagram_bytes - told_bytes(gs, hs, ss));
	d.guests = std::move(gs);
	d.holders = std::move(hs);
	d.storing = std::move(ss);
	if (const Heard *h = layout.is_node(x) ? nullptr : ev.fresh_said(x, 0, now))
		d.over = over.count(h->told.request()) > 0;
	return d;
}

void Coordinator::poll(Sender &sender, int32_t x, uint64_t now) const
{
	Datagram d = tells(sender, x, -1, now);
	d.asking = true;
	sender.send(x, std::move(d));
}

}	// namespace protocol
