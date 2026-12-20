// The others' records of a request (peer_records.h).
#include "protocol/node/membership/peer_records.h"

#include <algorithm>

namespace protocol {

int32_t PeerRecords::last_stage_progress(uint64_t attempt) const
{
	auto it = last_stage_done.find(attempt);
	return it == last_stage_done.end() ? last_stage_watermark : std::max(last_stage_watermark, it->second);
}

bool PeerRecords::done_by(const ValueName &n, uint64_t attempt, const Directory &directory, const ValueRoles &r,
			  const Layout &layout) const
{
	const int32_t g = r.made_stage(n);
	if (g < 0)
		return false;
	if (last_stage_progress(attempt) >= n.step)
		return true;
	for (const auto &[x, p] : peers)
		if (p.attempt == attempt && p.done != no_step && p.done >= n.step && directory[x].shard >= 0 && layout.stage(directory[x].shard) >= g)
			return true;
	return false;
}

void PeerRecords::attempt_begins(uint64_t attempt)
{
	last_stage_watermark = low_watermark_ = attempt_start(attempt);
	last_stage_done.erase(last_stage_done.begin(), last_stage_done.lower_bound(attempt));
}

void PeerRecords::record_in(int x, const PeerStatus &s)
{
	peers.insert_or_assign(x, s);
	if (s.last_stage && s.done != no_step) {
		auto [it, fresh] = last_stage_done.try_emplace(s.attempt, s.done);
		it->second = std::max(it->second, s.done);
	}
}

void PeerRecords::forget(int x)
{
	peers.erase(x);
}

bool PeerRecords::has(int x, const ValueName &n, uint64_t attempt, const Directory &directory, const ValueRoles &r,
		      const Layout &layout) const
{
	if (!layout.is_node(x) || directory[x].shard < 0)
		return false;
	auto p = peers.find(x);
	if (p == peers.end() || p->second.attempt != attempt || p->second.done == no_step)
		return false;
	const int32_t q = directory[x].shard;
	if (!ValueRoles::of_stage_step(n))
		return false;
	// (the head's partial sum: the last stage's sum stands for it)
	return layout.stage(q) == r.made_stage(n) && p->second.done >= n.step;
}

}	// namespace protocol
