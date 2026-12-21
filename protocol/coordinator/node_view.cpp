#include "protocol/coordinator/node_view.h"

#include <algorithm>


namespace protocol {

const RequestStatus *status_in(const NodeRecord &r, uint32_t request_id)
{
	for (const RequestStatus &s : r.requests)
		if (s.request_id == request_id)
			return &s;
	return nullptr;
}

// ---- NodeView

NodeView::NodeView(const Layout &l, const Settings &s, uint32_t request_id) : layout(l), set(s), request_id(request_id)
{
	seen.resize(layout.N);
	contacts.resize(layout.N);
	asked_at.assign(layout.N, 0);
	failed_.assign(layout.N, 0);
	heard_by_neighbours_.assign(layout.N, 0);
	reporter_.assign(layout.N, -1);
	shard_of_.assign(layout.N, -1);
	on_.resize(layout.S);
	for (int n = 0; n < layout.N; n++)	// at first the coordinator knows the layout: every node's home shard
		known_on(n, layout.home(n));
}

void NodeView::known_on(int n, int32_t q)
{
	const int32_t was = shard_of_[n];
	if (was == q)
		return;
	if (was >= 0 && was < layout.S) {
		std::vector<int> &v = on_[was];
		v.erase(std::lower_bound(v.begin(), v.end(), n));
	}
	shard_of_[n] = q;
	if (q >= 0 && q < layout.S) {
		std::vector<int> &v = on_[q];
		v.insert(std::lower_bound(v.begin(), v.end(), n), n);
	}
}

std::vector<int> NodeView::near(int n) const
{
	std::vector<int> out;
	const int32_t q = shard_of_[n] >= 0 ? shard_of_[n] : layout.home(n);
	for (int s : layout.neighbour_shards(q))
		out.insert(out.end(), on_[s].begin(), on_[s].end());
	return out;
}

// The newest record: one told later in the node's life, or in a later life (an older one is a telling that came late)
void NodeView::record_in(int n, NodeRecord &&rec, uint64_t asked, uint64_t now)
{
	ViewEntry &s = seen[n];
	for (const NeighbourReport &h : rec.heard)
		heard_of(n, h, asked, now);
	if (!s.t || rec.version > s.record.version || (rec.version == s.record.version && rec.counter >= s.record.counter)) {
		known_on(n, rec.shard);
		rec.heard.clear();
		s.record = std::move(rec);
		s.t = now;
	}
}

// What node r said it has of node x (ask_neighbours): when it last heard from x, and x's record as far as r has it,
// taken when newer than the one the coordinator has. A newer version: x has moved or restarted since, and what the
// record said of its requests and checkpoints no longer counts; what r has of x's part of this request is at r's
// version of x
// How long ago r heard from x is dated from the question its answer answers: r made the record after the question
// went, so it heard from x at least that long before the question. Dated from the answer's arrival, a record that
// came late (a datagram held seconds in flight) would say that x was heard more lately than it was, and a failed node
// would stay there for the coordinator as much longer. An answer to a question it no longer knows says nothing of when.
// Heard after the coordinator asked x (or within failure_timeout_ms, x failed), x was alive then: its time to be heard
// of counts from then (heard_at), not from the answer's arrival, which may be late
void NodeView::heard_of(int r, const NeighbourReport &h, uint64_t asked, uint64_t now)
{
	const int x = h.node;
	if (!set.ask_neighbours || !layout.is_node(x) || x == r)
		return;
	if (asked && h.ago_ms >= 0 && ms_ns(h.ago_ms) <= asked) {
		const uint64_t t = asked - ms_ns(h.ago_ms);
		if (t > heard_by_neighbours_[x]) {
			heard_by_neighbours_[x] = t;
			reporter_[x] = r;
		}
		if ((asked_at[x] && t >= asked_at[x]) || (failed_[x] && now - t <= ms_ns(set.failure_timeout_ms)))
			heard_at(x, t);
	}
	ViewEntry &s = seen[x];
	if (!h.version || (s.t && (h.version < s.record.version || (h.version == s.record.version && h.counter <= s.record.counter))))
		return;
	if (h.version != s.record.version) {
		s.record.requests.clear();
		s.record.checkpoints.clear();
	}
	s.record.shard = h.shard;
	s.record.ready = h.ready;
	s.record.version = h.version;
	s.record.counter = h.counter;
	if (h.has_said) {
		RequestStatus sd = h.said;
		sd.request_id = request_id;
		auto it = std::find_if(s.record.requests.begin(), s.record.requests.end(), [&](const RequestStatus &o) { return o.request_id == request_id; });
		if (it != s.record.requests.end())
			*it = sd;
		else
			s.record.requests.push_back(sd);
	}
	s.t = now;
	known_on(x, h.shard);
}

void NodeView::heard(int n)
{
	if (asked_at[n]) {
		due.erase({ asked_at[n], n });
		asked_at[n] = 0;
	}
	if (failed_[n]) {
		failed_[n] = 0;
		flips.push_back({ n, false });
	}
}

void NodeView::heard_at(int n, uint64_t t)
{
	if (asked_at[n])
		due.erase({ asked_at[n], n });
	asked_at[n] = t;
	due.insert({ t, n });
	if (failed_[n]) {
		failed_[n] = 0;
		flips.push_back({ n, false });
	}
}

void NodeView::asked(int n, uint64_t now)
{
	if (!failed_[n] && !asked_at[n]) {
		asked_at[n] = now;
		due.insert({ now, n });
	}
}

void NodeView::judge(uint64_t now)
{
	while (!due.empty() && now - due.begin()->first > ms_ns(set.failure_timeout_ms)) {
		const int n = due.begin()->second;
		due.erase(due.begin());
		asked_at[n] = 0;
		failed_[n] = 1;
		flips.push_back({ n, true });
	}
}

bool NodeView::suspect(int n, uint64_t now) const
{
	const uint64_t last = std::max({ contacts[n].heard, set.ask_neighbours ? heard_by_neighbours_[n] : 0, since_ });
	return !failed_[n] && now - last > 2 * ms_ns(set.poll_ms);
}

bool NodeView::said_heard(int x, int n, uint64_t now) const
{
	return reporter_[n] == x && heard_by_neighbours_[n] && now - heard_by_neighbours_[n] <= ms_ns(set.failure_timeout_ms);
}

View NodeView::view(uint64_t now) const
{
	View v(*this, now);
	for (int n = 0; n < layout.N; n++)
		if (seen[n].t && !failed(n, now))
			v.add(n, seen[n]);
	return v;
}

// ---- PollSchedule

PollSchedule::PollSchedule(const Layout &l, const Settings &s, uint32_t request_id) : layout(l), set(s), request_id(request_id)
{
	poll_gap.assign(layout.N, 1);
	poll_due.assign(layout.N, 0);
	last_probe.assign(layout.N, 0);
	probe_now.assign(layout.N, 0);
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
	poll_number_++;
	polled[poll_number_ % polls_kept] = now;
}

// backoff_max: a failed node wanted is polled, and asked of, every 2, 4, 8 ... periods up to backoff_max (0: every
// period), the first time in the period it is declared failed; every period again once anyone hears of it; and in every
// poll while a pending decision rests on whether it is alive (probe_now)
std::vector<char> PollSchedule::due(const NodeView &nodes, const std::vector<char> &wanted, uint64_t now)
{
	std::vector<char> d(layout.N, 0);
	for (int n = 0; n < layout.N; n++) {
		if (!wanted[n] && !probe_now[n]) {
			if (!nodes.failed(n, now))
				poll_gap[n] = 1;
			continue;
		}
		d[n] = 1;
		if (!nodes.failed(n, now) || set.backoff_max <= 0) {
			poll_gap[n] = 1;
		} else {
			if (poll_gap[n] < 2) {
				poll_gap[n] = 2;
				poll_due[n] = poll_number_;
			}
			d[n] = poll_number_ >= poll_due[n];
			if (d[n]) {
				poll_due[n] = poll_number_ + poll_gap[n];
				poll_gap[n] = std::min<uint32_t>(2 * poll_gap[n], (uint32_t)std::max(set.backoff_max, 2));
			}
			d[n] = d[n] || probe_now[n];
		}
		if (d[n])
			last_probe[n] = poll_number_;
	}
	return d;
}

std::vector<int> PollSchedule::checkpoint_locations(int q, int32_t step, int self, const View &v, uint32_t latest) const
{
	std::vector<int> out;
	for (const auto &[n, s] : v)
		if (n != self && s->record.shard >= 0 && s->record.shard < layout.S &&
		    std::any_of(s->record.checkpoints.begin(), s->record.checkpoints.end(),
				[&](const CheckpointEntry &c) { return c.request_id == request_id && c.shard == q && c.step == step; }))
			out.push_back(n);
	std::stable_sort(out.begin(), out.end(), [&](int a, int b) { return (v.nodes().of(a).poll == latest) > (v.nodes().of(b).poll == latest); });
	return out;
}

}	// namespace protocol
