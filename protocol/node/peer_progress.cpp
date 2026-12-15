// How far the other nodes are in a request (peer_progress.h).
#include "protocol/node/peer_progress.h"

#include <algorithm>

namespace protocol {

int32_t PeerProgress::top(uint64_t attempt) const
{
	auto it = last_stage_done.find(attempt);
	return it == last_stage_done.end() ? top_ : std::max(top_, *it->second.rbegin());
}

void PeerProgress::record_in(int x, const PeerStatus &s)
{
	auto [it, fresh] = peers.try_emplace(x, s);
	if (!fresh) {
		count_out(it->second);
		it->second = s;
	}
	if (s.last_stage && s.done != NO_STATE)
		last_stage_done[s.attempt].insert(s.done);
}

void PeerProgress::forget(int x)
{
	auto it = peers.find(x);
	if (it == peers.end())
		return;
	count_out(it->second);
	peers.erase(it);
}

// record s's step out of last_stage_done, if it is there
void PeerProgress::count_out(const PeerStatus &s)
{
	if (!s.last_stage || s.done == NO_STATE)
		return;
	auto a = last_stage_done.find(s.attempt);
	a->second.erase(a->second.find(s.done));
	if (a->second.empty())
		last_stage_done.erase(a);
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
	if (x >= lay.N || directory[x].shard < 0)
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
