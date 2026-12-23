// The coordinator's role, on the node that holds it (Node::Role): its polls, its decisions of each lane's request and of
// the nodes, and the requests it admits.
#include <algorithm>
#include <cstdlib>
#include <format>

#include "protocol/node.h"

namespace protocol {

void Node::poll(int32_t x)
{
	const std::vector<Guest> gs = layout.is_node(x) ? guests_for(x) : std::vector<Guest>{};
	const std::vector<Guest> hs = layout.is_node(x) ? holders_for(x) : std::vector<Guest>{};
	int first = -1;
	for (const Lane &l : lanes_)	// a requester's: the lane its request is in
		if (l.told.request().requester == x)
			first = l.k;
	Datagram d = head_to(x, first, datagram_bytes - 8 * (gs.size() + hs.size()));
	d.asking = true;
	d.guests = gs;
	d.holders = hs;
	send(x, std::move(d));
}

// every node asked once each half timeout, a few at a time (all at once as it takes the role: Role::poll_now): a tick's
// share of a period's polls. One that does not answer is asked again as any node asked is (Evidence::repeat_unanswered_asks),
// until heard or taken as absent: what it decides waits for them (Evidence::settled)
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

// of the nodes by shard that `by_shard` lists, those of the stages node x is near: a few at a time, in turn
std::vector<Guest> Node::near(int32_t x, const std::map<int32_t, std::set<int32_t>> &by_shard) const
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
		out.push_back(all[(k + role_->poll_at / (uint32_t)layout.N) % all.size()]);
	return out;
}

// the nodes not on their home ...
std::vector<Guest> Node::guests_for(int32_t x) const
{
	return near(x, graph.guests());
}

// ... and those that hold what they made on a shard with a KV cache they let go of, as their records say (note_made):
// who lacks a value made there asks them too. The coordinator counts such a value as held (View::stage_made), so it
// starts no attempt for it: whoever is to take the value must come to know of whom
std::vector<Guest> Node::holders_for(int32_t x) const
{
	return near(x, graph.holders());
}

// ---- its decisions

// its decisions, each period: of each lane's request, as if it were alone; of the nodes, whatever the requests (Assign);
// and whether the requesters of those in the lanes are there. A request it does not have yet is left as it is
void Node::decide()
{
	for (Lane &l : lanes_) {
		if (l.run && l.run->req)
			decide_on(l);
		if (const int32_t x = l.told.request().requester; l.told.live() && !ev.fresh(x, now)) {
			if (!ev.heard_of(x))
				ev.judge_from(x, now);
			else if (ev.ask_due(x, now))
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
	View v(graph, l.run->steps, told, l.terms.retention_steps, believed(l));
	if (const auto c = v.advance(switches.checkpoint_copies); c && *c > told.completed) {
		net.log(std::format("node {}: request {}: checkpoint {} completed", id, told.request().str(), *c));
		told.completed = *c;
	}
	told.watermark = std::max(told.watermark, v.lowest());
	if (!ev.settled_on(l.k, id, now) || (terms.attempts_most >= 0 && (int64_t)told.attempt.number >= terms.attempts_most))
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
	const std::vector<char> *whole = in->values.get(request_name(in->request));
	if (!whole || !ev.fresh_said(in->request.requester, 0, now))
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
	std::vector<char> bytes = *whole;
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

}	// namespace protocol
