// How far the other nodes are in a request (peer_progress.h).
#include "protocol/node/peer_progress.h"

#include <algorithm>

namespace protocol {

int32_t PeerProgress::top(uint64_t attempt) const
{
	auto it = last_stage_done.find(attempt);
	return it == last_stage_done.end() ? top_ : std::max(top_, it->second);
}

void PeerProgress::attempt_begins(uint64_t attempt)
{
	top_ = attempt_start(attempt);
	last_stage_done.erase(last_stage_done.begin(), last_stage_done.lower_bound(attempt));
}

void PeerProgress::record_in(int x, const PeerStatus &s)
{
	peers.insert_or_assign(x, s);
	if (s.last_stage && s.done != NO_STATE) {
		auto [it, fresh] = last_stage_done.try_emplace(s.attempt, s.done);
		it->second = std::max(it->second, s.done);
	}
}

void PeerProgress::forget(int x)
{
	peers.erase(x);
}

bool PeerProgress::passed(int x, const ValueName &n, const Directory &directory, const ValueRoles &r) const
{
	auto it = made_by_.find(x);
	const int64_t o = r.order(n);
	return it != made_by_.end() && o >= 0 && o < it->second && r.makes(directory[x].shard, n);
}

bool PeerProgress::has(int x, const ValueName &n, uint64_t attempt, const Directory &directory, const ValueRoles &r,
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

void PeerProgress::allreduces_told(int32_t step, int done)
{
	if (step < told_step_)
		return;
	told_allreduces_ = step > told_step_ ? done : std::max(told_allreduces_, done);
	told_step_ = step;
}

std::optional<int64_t> PeerProgress::made_by(int x, int64_t o)
{
	auto [it, fresh] = made_by_.try_emplace(x, o);
	if (!fresh && o <= it->second)
		return std::nullopt;
	const int64_t before = fresh ? -1 : it->second;
	it->second = o;
	return before;
}

void PeerProgress::state_dropped()
{
	told_step_ = -1;
	told_allreduces_ = 0;
	made_by_.clear();
}

}	// namespace protocol
