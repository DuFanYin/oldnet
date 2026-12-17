#include "protocol/client/node_view.h"

#include <algorithm>

using namespace base;

namespace protocol {

const RequestStatus *said(const NodeRecord &r, uint32_t req_id)
{
	for (const RequestStatus &s : r.requests)
		if (s.req_id == req_id)
			return &s;
	return nullptr;
}

// ---- NodeView

NodeView::NodeView(const Layout &l, const Settings &s, uint32_t req_id) : lay(l), set(s), req_id(req_id)
{
	seen.resize(lay.N);
	contacts.resize(lay.N);
	hearers.resize(lay.N);
	heard_by_neighbours_.assign(lay.N, 0);
	shard_of_.resize(lay.N);
	for (int n = 0; n < lay.N; n++)	// at first the client knows the layout: every node's home shard
		shard_of_[n] = lay.home(n);
}

// The newest record: one told later in the node's life, or in a later life (an older one is a telling that came late)
void NodeView::record_in(int n, NodeRecord &&rec, uint64_t asked, uint64_t now)
{
	ViewEntry &s = seen[n];
	for (const NeighbourReport &h : rec.heard)
		heard_of(n, h, asked, now);
	if (!s.t || rec.version > s.rec.version || (rec.version == s.rec.version && rec.counter >= s.rec.counter)) {
		shard_of_[n] = rec.shard;
		rec.heard.clear();
		s.rec = std::move(rec);
		s.t = now;
	}
}

// What node r said it has of node x (ask_neighbours): when it last heard from x, and x's record as far as r has it,
// taken when newer than the one the client has. A newer version: x has moved or restarted since, and what the
// record said of its requests and checkpoints no longer counts; what r has of x's part of this request is at r's
// version of x
// How long ago r heard from x is dated from the question its answer answers: r made the record after the question
// went, so it heard from x at least that long before the question. Dated from the answer's arrival, a record that
// came late (a datagram held seconds on its way) would say that x was heard more lately than it was, and a node gone
// would stay there for the client as much longer. An answer to a question it no longer knows says nothing of when
void NodeView::heard_of(int r, const NeighbourReport &h, uint64_t asked, uint64_t now)
{
	const int x = h.node;
	if (!set.ask_neighbours || !lay.is_node(x) || x == r)
		return;
	if (asked && h.ago_ms >= 0 && ms_ns(h.ago_ms) <= asked) {
		const uint64_t t = asked - ms_ns(h.ago_ms);
		uint64_t &w = hearers[x][r];
		w = std::max(w, t);
		heard_by_neighbours_[x] = std::max(heard_by_neighbours_[x], t);
	}
	ViewEntry &s = seen[x];
	if (!h.version || (s.t && (h.version < s.rec.version || (h.version == s.rec.version && h.counter <= s.rec.counter))))
		return;
	if (h.version != s.rec.version) {
		s.rec.requests.clear();
		s.rec.checkpoints.clear();
	}
	s.rec.shard = h.shard;
	s.rec.ready = h.ready;
	s.rec.version = h.version;
	s.rec.counter = h.counter;
	if (h.has_said) {
		RequestStatus sd = h.said;
		sd.req_id = req_id;
		auto it = std::find_if(s.rec.requests.begin(), s.rec.requests.end(), [&](const RequestStatus &o) { return o.req_id == req_id; });
		if (it != s.rec.requests.end())
			*it = sd;
		else
			s.rec.requests.push_back(sd);
	}
	s.t = now;
	shard_of_[x] = h.shard;
}

bool NodeView::gone(int n, uint64_t now) const
{
	if (set.ask_neighbours && heard_by_neighbours_[n] && now - heard_by_neighbours_[n] <= ms_ns(set.gone_ms))
		return false;
	return contacts[n].heard ? !contacts[n].there(set, now) : now - since_ > ms_ns(set.gone_ms);
}

bool NodeView::quiet(int n, uint64_t now) const
{
	const uint64_t last = std::max({ contacts[n].heard, set.ask_neighbours ? heard_by_neighbours_[n] : 0, since_ });
	return !gone(n, now) && now - last > 2 * ms_ns(set.poll_ms);
}

bool NodeView::said_heard(int x, int n, uint64_t now) const
{
	auto h = hearers[n].find(x);
	return h != hearers[n].end() && now - h->second <= ms_ns(set.gone_ms);
}

View NodeView::view(uint64_t now) const
{
	View v(*this, now);
	for (int n = 0; n < lay.N; n++)
		if (seen[n].t && !gone(n, now))
			v.add(n, seen[n]);
	return v;
}

// The holders: by step, the nodes in the view on a shard (ready or loading it) that say they hold shard q's checkpoint
// at it, written or not: any (any_holder), or a giver of q (Layout::gives_checkpoint). X(q, -1) is not held: every
// node has it
std::map<int32_t, std::set<int>> NodeView::holders_of(int q, const View &v) const
{
	std::map<int32_t, std::set<int>> out;
	for (const auto &[n, s] : v)
		if (s->rec.shard >= 0 && s->rec.shard < lay.S)
			for (const CheckpointEntry &c : s->rec.checkpoints)
				if (c.req_id == req_id && c.shard == q && c.step >= 0 &&
				    (set.any_holder || lay.gives_checkpoint(n, s->rec.shard, q)))
					out[c.step].insert(n);
	return out;
}

// What the records of the nodes in view v say of each shard: its front, the farthest of the states its ready nodes hold
// and of the checkpoints of it written in a storage (the empty state at least); its start state, the least its nodes
// say; whether one says it must start over. Of each stage, the least step its shards use the values after (used_after:
// the lower of a shard's front and start state) and the farthest front of its shards, and the shards that must start
// over (PollData).
void NodeView::compute_stage_fronts_and_shards_must_start_over(const View &v, std::vector<StageFronts> &stages,
								 std::vector<int32_t> &shards_must_start_over) const
{
	std::vector<int32_t> front((size_t)lay.S, -1), start((size_t)lay.S, NO_STATE);
	std::vector<char> starting((size_t)lay.S, 0);
	for (const auto &[n, s] : v) {
		for (const CheckpointEntry &c : s->rec.checkpoints)
			if (c.req_id == req_id && c.written && c.shard >= 0 && c.shard < lay.S)
				front[(size_t)c.shard] = std::max(front[(size_t)c.shard], c.step);
		const RequestStatus *sd = said(s->rec, req_id);
		if (!sd || s->rec.shard < 0 || s->rec.shard >= lay.S || !s->rec.ready)
			continue;
		const size_t q = (size_t)s->rec.shard;
		if (sd->done != NO_STATE)
			front[q] = std::max(front[q], sd->done);
		if (sd->start_state != NO_STATE && (start[q] == NO_STATE || sd->start_state < start[q]))
			start[q] = sd->start_state;
		starting[q] = starting[q] || sd->must_start_over;
	}
	stages.assign((size_t)lay.G, StageFronts{ INT32_MAX, -1 });
	shards_must_start_over.clear();
	for (int q = 0; q < lay.S; q++) {
		StageFronts &f = stages[(size_t)lay.stage(q)];
		const int32_t used_after = start[(size_t)q] == NO_STATE ? front[(size_t)q] : std::min(front[(size_t)q], start[(size_t)q]);
		f.used_after = std::min(f.used_after, used_after);
		f.farthest_front = std::max(f.farthest_front, front[(size_t)q]);
		if (starting[(size_t)q])
			shards_must_start_over.push_back(q);
	}
}

// ---- PollSchedule

PollSchedule::PollSchedule(const Layout &l, const Settings &s) : lay(l), set(s)
{
	poll_gap.assign(lay.N, 1);
	poll_due.assign(lay.N, 0);
	last_probe.assign(lay.N, 0);
	probe_now.assign(lay.N, 0);
}

bool PollSchedule::period_due(uint64_t now)
{
	if (now - t_poll < ms_ns(set.poll_ms))
		return false;
	t_poll = now;
	return true;
}

void PollSchedule::next(uint64_t now)
{
	poll_no_++;
	polled[poll_no_ % POLLS_KEPT] = now;
}

// backoff_max: a node gone is polled, and asked of, every 2, 4, 8 ... periods up to backoff_max (0: every period), the
// first time in the period it is taken to be gone; every period again once anyone hears of it; and in every poll while
// a pending decision rests on whether it is there (probe_now)
std::vector<char> PollSchedule::due(const NodeView &nodes, uint64_t now)
{
	std::vector<char> d(lay.N, 1);
	for (int n = 0; n < lay.N; n++) {
		if (!nodes.gone(n, now) || set.backoff_max <= 0) {
			poll_gap[n] = 1;
		} else {
			if (poll_gap[n] < 2) {
				poll_gap[n] = 2;
				poll_due[n] = poll_no_;
			}
			d[n] = poll_no_ >= poll_due[n];
			if (d[n]) {
				poll_due[n] = poll_no_ + poll_gap[n];
				poll_gap[n] = std::min<uint32_t>(2 * poll_gap[n], (uint32_t)std::max(set.backoff_max, 2));
			}
			d[n] = d[n] || probe_now[n];
		}
		if (d[n])
			last_probe[n] = poll_no_;
	}
	return d;
}

void PollSchedule::telling(const CommonCheckpoint &c)
{
	told_ = std::max(told_, c.common());
	told_below_ = std::max(told_below_, c.below());
}

std::vector<std::pair<int32_t, int>> PollSchedule::holders_for(int q, int32_t lo, int self, const View &v, uint32_t latest) const
{
	const NodeView &nodes = v.nodes();
	std::vector<std::pair<int32_t, int>> out;
	const std::map<int32_t, std::set<int>> h = nodes.holders_of(q, v);
	for (auto it = h.rbegin(); it != h.rend(); ++it) {
		const auto &[c, hs] = *it;
		if (c < lo)
			continue;
		std::vector<int> xs;
		for (int x : hs)
			if (x != self)
				xs.push_back(x);
		if (xs.empty())
			continue;
		std::stable_sort(xs.begin(), xs.end(), [&](int a, int b) { return (nodes.of(a).poll == latest) > (nodes.of(b).poll == latest); });
		if (xs.size() > 8)
			xs.resize(8);
		for (int x : xs)
			out.emplace_back(c, x);
	}
	return out;
}

}	// namespace protocol
