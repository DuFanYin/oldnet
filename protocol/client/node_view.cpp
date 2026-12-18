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

uint64_t NodeView::greatest_attempt(const View &v) const
{
	uint64_t top = 0;
	for (const auto &[n, s] : v)
		if (const RequestStatus *sd = said(s->rec, req_id))
			top = std::max(top, sd->attempt);
	return top;
}

int32_t NodeView::last_step(const View &v, uint64_t attempt, int32_t tok_top) const
{
	int32_t t = std::max(tok_top, attempt_start(attempt));
	for (const auto &[n, s] : v) {
		const RequestStatus *sd = said(s->rec, req_id);
		if (sd && sd->attempt == attempt && sd->done != NO_STATE && s->rec.shard >= 0 && s->rec.shard < lay.S &&
		    lay.last_stage(s->rec.shard))
			t = std::max(t, sd->done);
	}
	return t;
}

int32_t NodeView::least_front(const View &v, uint64_t attempt) const
{
	std::vector<int32_t> front(lay.S, attempt_start(attempt));
	for (const auto &[n, s] : v) {
		const RequestStatus *sd = said(s->rec, req_id);
		if (sd && sd->attempt == attempt && sd->done != NO_STATE && s->rec.shard >= 0 && s->rec.shard < lay.S)
			front[s->rec.shard] = std::max(front[s->rec.shard], sd->done);
	}
	return *std::min_element(front.begin(), front.end());
}

// ---- PollSchedule

PollSchedule::PollSchedule(const Layout &l, const Settings &s, uint32_t req_id) : lay(l), set(s), req_id(req_id)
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

std::vector<int> PollSchedule::holders_for(int q, int32_t step, int self, const View &v, uint32_t latest) const
{
	std::vector<int> out;
	for (const auto &[n, s] : v)
		if (n != self && s->rec.shard >= 0 && s->rec.shard < lay.S &&
		    std::any_of(s->rec.checkpoints.begin(), s->rec.checkpoints.end(),
				[&](const CheckpointEntry &c) { return c.req_id == req_id && c.shard == q && c.step == step; }))
			out.push_back(n);
	std::stable_sort(out.begin(), out.end(), [&](int a, int b) { return (v.nodes().of(a).poll == latest) > (v.nodes().of(b).poll == latest); });
	if (out.size() > HOLDERS_MOST)
		out.resize(HOLDERS_MOST);
	return out;
}

}	// namespace protocol
