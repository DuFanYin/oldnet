// This node's record (own_record.h): what it says of itself, and its telling.
#include "protocol/node/delivery/own_record.h"

#include <algorithm>


namespace protocol {

NodeRecord OwnRecord::record(bool with_stores, uint32_t request_id, const std::vector<int> &about) const
{
	const uint64_t now = clock.now();
	NodeRecord r;
	r.shard = assignment.shard();
	r.ready = assignment.ready();
	r.version = assignment.version();
	r.counter = counter_;
	if (with_stores) {
		r.stores.assign(assignment.stores().begin(), assignment.stores().end());
		r.checkpoints = checkpoints.poll_entries(request_id);
	}
	for (const auto &[k, d] : requests) {
		const NodeRequest &c = d.request;
		if (c.over()) {	// said, nothing else: the nodes its coordinator did not reach learn it so (Drop)
			RequestStatus s;
			s.request_id = k;
			s.attempt = c.attempt();
			s.over = true;
			r.requests.push_back(s);
		} else {
			r.requests.push_back(RequestStatus{ k, c.attempt(), c.kv_cache().held() ? c.kv_cache().done() : no_step, node_can_progress(c, assignment.ready()),
						   c.kv_cache().held() && c.computing().has_input(c.kv_cache().done() + 1, c.shape(), c.values(), layout, assignment.shard()),
						   c.values().tokens_held(c.shape().M()), false, retained_stages(c), d.catching.catching_up() });
		}
	}
	auto rq = requests.find(request_id);
	for (int x : about) {
		if (!layout.is_node(x) || x == id || r.heard.size() >= about_most)
			continue;
		const DirectoryEntry &e = directory[x];
		NeighbourReport h;
		h.node = x;
		const Contact &k = contacts.of(x);
		const bool knows = k.heard && now >= k.heard && !(clock.paused() && now - clock.paused() <= ms_ns(set.failure_timeout_ms));
		h.ago_ms = knows ? (int32_t)std::min<uint64_t>((now - k.heard) / 1000000, INT32_MAX) : -1;
		h.shard = e.shard;
		h.ready = e.ready;
		h.version = e.version;
		h.counter = e.counter;
		if (rq != requests.end()) {
			if (const PeerStatus *p = rq->second.request.heard.peers.of(x)) {
				h.has_said = true;
				h.said = RequestStatus{ request_id, p->attempt, p->done, p->can_progress, p->has_input };
			}
		}
		r.heard.push_back(h);
	}
	return r;
}

NodeRecord OwnRecord::next_record(bool with_stores, uint32_t request_id, const std::vector<int> &about)
{
	counter_++;
	NodeRecord r = record(with_stores, request_id, about);
	if (log.tracing())
		for (const RequestStatus &s : r.requests) {
			auto [it, fresh] = told_can_progress.try_emplace(s.request_id, !s.can_progress);
			if (s.over || it->second == s.can_progress)
				continue;
			it->second = s.can_progress;
			log.transition("CanProgress", s.request_id, s.attempt, "step={} value={}", s.done, (int)s.can_progress);
		}
	return r;
}


std::vector<int32_t> OwnRecord::retained_stages(const NodeRequest &c) const
{
	std::vector<int32_t> out;
	for (const auto &[w, k] : c.values().made_of())
		if (!(w.first == v_hidden && w.second == layout.G - 1))	// the head's input
			out.push_back(w.first == v_partial ? layout.stage(w.second) : w.second);
	std::sort(out.begin(), out.end());
	out.erase(std::unique(out.begin(), out.end()), out.end());
	return out;
}

std::vector<int> OwnRecord::neighbours() const
{
	const int q = assignment.shard();
	std::vector<int> whom = directory.neighbours(q);
	std::vector<char> told(layout.G, 0);	// the stages whose nodes are told
	for (const auto &[k, d] : requests) {
		const NodeRequest &c = d.request;
		if (!c.over())
			for (int32_t g : retained_stages(c))
				if (g >= 0 && g < layout.G && (q < 0 || g != layout.stage(q)))
					for (int32_t t : { g, g + 1 })
						if (t < layout.G)
							told[t] = 1;
	}
	for (int g = 0; g < layout.G; g++)
		if (told[g])
			for (int x : directory.ready_on_stage(g))
				whom.push_back(x);
	std::sort(whom.begin(), whom.end());
	whom.erase(std::unique(whom.begin(), whom.end()), whom.end());
	return whom;
}

OwnRecord::News OwnRecord::news_now() const
{
	News n{ assignment.shard(), assignment.ready(), assignment.version(), {} };
	for (const auto &[k, d] : requests) {
		const NodeRequest &c = d.request;
		if (c.over())
			n.requests.push_back(News::Of{ k, c.attempt(), true, false, false, {} });
		else
			n.requests.push_back(News::Of{ k, c.attempt(), false, node_can_progress(c, assignment.ready()), d.catching.catching_up(), retained_stages(c) });
	}
	return n;
}

bool OwnRecord::news()
{
	News n = news_now();
	if (n == told)
		return false;
	told = std::move(n);
	retold = false;
	return true;
}

bool OwnRecord::retell()
{
	if (retold)
		return false;
	retold = true;
	return true;
}

bool OwnRecord::earlier_life(uint64_t v, int32_t s, bool rd, int64_t counter) const
{
	const uint64_t own = assignment.version();
	return v > own || (v == own && (s != assignment.shard() || rd != assignment.ready() || (counter >= 0 && (uint64_t)counter > counter_)));
}

}	// namespace protocol
