// This node's record (own_record.h): what it says of itself, and its telling.
#include "protocol/node/own_record.h"

#include <algorithm>

using namespace base;

namespace protocol {

NodeRecord OwnRecord::record(bool with_stores, uint32_t req_id, const std::vector<int> &about) const
{
	const uint64_t now = clock.now();
	NodeRecord r;
	r.shard = membership.shard();
	r.ready = membership.ready();
	r.version = membership.version();
	r.counter = counter_;
	if (with_stores) {
		r.stores.assign(membership.stores().begin(), membership.stores().end());
		r.checkpoints = checkpoints.said(req_id);
	}
	for (const auto &[k, c] : requests)
		if (c.over) {	// said, nothing else: the nodes its client did not reach learn it so (Drop)
			RequestStatus s;
			s.req_id = k;
			s.attempt = c.attempt;
			s.over = true;
			r.requests.push_back(s);
		} else
			r.requests.push_back(RequestStatus{ k, c.attempt, c.state.held() ? c.state.done() : NO_STATE, said_usable(c),
						   c.state.held() && c.computing.has_input(c.state.done() + 1, c.shape, c.kept, lay, membership.shard()),
						   fetching(c), c.state.catching_up() && !c.state.caught_up(), c.top(),
						   c.tokens_held() });
	auto rq = requests.find(req_id);
	for (int x : about) {
		if (!lay.is_node(x) || x == id || r.heard.size() >= ABOUT_MOST)
			continue;
		const DirectoryEntry &e = directory[x];
		NeighbourReport h;
		h.node = x;
		const Contact &k = contacts.of(x);
		const bool knows = k.heard && now >= k.heard && !(clock.stalled() && now - clock.stalled() <= ms_ns(set.gone_ms));
		h.ago_ms = knows ? (int32_t)std::min<uint64_t>((now - k.heard) / 1000000, INT32_MAX) : -1;
		h.shard = e.shard;
		h.ready = e.ready;
		h.version = e.version;
		h.counter = e.counter;
		if (rq != requests.end()) {
			if (const PeerStatus *p = rq->second.peers.of(x)) {
				h.has_said = true;
				h.said = RequestStatus{ req_id, p->attempt, p->done, p->usable, p->has_input, p->getting };
				h.said.top = p->top;
			}
		}
		r.heard.push_back(h);
	}
	return r;
}

bool OwnRecord::said_usable(const NodeRequest &c) const
{
	const NodeFacts &node = membership.facts();
	return c.usable(node) || (fetching(c) && !c.wait.stuck()) || c.best_source(checkpoints.of(c.id), node).own;
}

bool OwnRecord::fetching(const NodeRequest &c) const
{
	return c.fetching(checkpoints.of(c.id), membership.facts());
}

// this node's record told (why: REC_*), one more telling of it (counter); a poll's answer has the shards its
// storage holds, and names its request (what goes to a client does: ClientRoles)
Msg OwnRecord::told_record(uint16_t why, uint32_t echo, uint32_t req_id, const std::vector<int> &about)
{
	counter_++;
	Msg m = transport.msg(K_RECORD, req_id);
	set_why(m.h, why);
	set_echo(m.h, echo);
	m.data = pack_record(record(why == REC_POLL, req_id, about));
	return m;
}

void OwnRecord::tell(uint16_t why, const std::vector<int> &whom, uint32_t echo, uint32_t req_id, const std::vector<int> &about)
{
	const Msg m = told_record(why, echo, req_id, about);
	for (int n : whom)
		transport.to(n, Msg(m), false);
}

void OwnRecord::answer_poll(const ReturnPath &from, uint32_t echo, uint32_t req_id, const std::vector<int> &about)
{
	transport.answer(from, told_record(REC_POLL, echo, req_id, about), false);
}

bool OwnRecord::tells_now()
{
	const uint64_t now = clock.now();
	if (now - last_said < ms_ns(set.poll_ms))
		return false;
	last_said = now;
	return true;
}

bool OwnRecord::earlier_life(uint64_t v, int32_t s, bool rd, int64_t counter) const
{
	const uint64_t own = membership.version();
	return v > own || (v == own && (s != membership.shard() || rd != membership.ready() || (counter >= 0 && (uint64_t)counter > counter_)));
}

}	// namespace protocol
