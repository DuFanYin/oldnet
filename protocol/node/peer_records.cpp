// The others' records of a request (peer_records.h).
#include "protocol/node/peer_records.h"

#include <algorithm>

namespace protocol {

int32_t PeerRecords::top(uint64_t attempt) const
{
	auto it = last_stage_done.find(attempt);
	return it == last_stage_done.end() ? top_ : std::max(top_, it->second);
}

void PeerRecords::attempt_begins(uint64_t attempt)
{
	top_ = least_front_ = attempt_start(attempt);
	last_stage_done.erase(last_stage_done.begin(), last_stage_done.lower_bound(attempt));
}

void PeerRecords::record_in(int x, const PeerStatus &s)
{
	peers.insert_or_assign(x, s);
	if (s.last_stage && s.done != NO_STATE) {
		auto [it, fresh] = last_stage_done.try_emplace(s.attempt, s.done);
		it->second = std::max(it->second, s.done);
	}
}

void PeerRecords::forget(int x)
{
	peers.erase(x);
}

bool PeerRecords::has(int x, const ValueName &n, uint64_t attempt, const Directory &directory, const ValueRoles &r,
		      const Layout &lay) const
{
	if (!lay.is_node(x) || directory[x].shard < 0)
		return false;
	auto p = peers.find(x);
	if (p == peers.end() || p->second.attempt != attempt || p->second.done == NO_STATE)
		return false;
	const int32_t q = directory[x].shard;
	if (n.kind != V_HIDDEN && !ValueRoles::of_allreduce(n))
		return false;
	// (the head's partial sum: the last stage's sum stands for it)
	return lay.stage(q) == r.made_stage(n) && p->second.done >= n.step;
}

}	// namespace protocol
