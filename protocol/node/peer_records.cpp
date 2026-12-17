// The others' records of a request (peer_records.h).
#include "protocol/node/peer_records.h"

#include <algorithm>

namespace protocol {

void PeerRecords::attempt_begins(uint64_t attempt)
{
	top_ = attempt_start(attempt);
	last_stage_done = -1;
}

void PeerRecords::record_in(int x, const PeerStatus &s)
{
	peers.insert_or_assign(x, s);
	if (s.last_stage && s.done != NO_STATE)
		last_stage_done = std::max(last_stage_done, s.done);
}

void PeerRecords::poll_heard(std::vector<StageFronts> &&stages, std::vector<int32_t> &&shards_must_start_over,
			     int32_t collected)
{
	stages_ = std::move(stages);
	shards_must_start_over_ = std::move(shards_must_start_over);
	collected_ = std::max(collected_, collected);
	poll_heard_ = true;
}

void PeerRecords::shard_left()
{
	stages_.clear();
	shards_must_start_over_.clear();
	poll_heard_ = false;
}

void PeerRecords::forget(int x)
{
	peers.erase(x);
}

bool PeerRecords::has(int x, const ValueName &n, const Directory &directory, const ValueRoles &r, const Layout &lay) const
{
	if (!lay.is_node(x) || directory[x].shard < 0)
		return false;
	auto p = peers.find(x);
	if (p == peers.end() || p->second.done == NO_STATE)
		return false;
	const int32_t q = directory[x].shard;
	if (n.kind != V_HIDDEN && !ValueRoles::of_allreduce(n))
		return false;
	// (the head's partial sum: the last stage's sum stands for it)
	return lay.stage(q) == r.made_stage(n) && p->second.done >= n.step;
}

}	// namespace protocol
