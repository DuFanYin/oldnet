// What came straight from the other nodes in a request (peer_arrivals.h).
#include "protocol/node/delivery/peer_arrivals.h"

#include <algorithm>

namespace protocol {

bool PeerArrivals::passed(int x, const ValueName &n, const Directory &directory, const ValueRoles &r) const
{
	auto it = made_by_.find(x);
	const int64_t o = r.order(n);
	return it != made_by_.end() && o >= 0 && o < it->second && r.makes(directory[x].shard, n);
}

bool PeerArrivals::shows_made(const ValueName &n, const Directory &directory, const ValueRoles &r) const
{
	if (ValueRoles::of_allreduce(n) && n.step == told_step_ && ValueRoles::allreduce_position(n.allreduce) < told_allreduces_)
		return true;
	for (const auto &[x, by] : made_by_)
		if (passed(x, n, directory, r))
			return true;
	const int32_t i = r.input_of_step(n);
	return i >= 0 && i <= told_step_;
}

void PeerArrivals::allreduces_told(int32_t step, int done)
{
	if (step < told_step_)
		return;
	told_allreduces_ = step > told_step_ ? done : std::max(told_allreduces_, done);
	told_step_ = step;
}

std::optional<int64_t> PeerArrivals::made_by(int x, int64_t o)
{
	auto [it, fresh] = made_by_.try_emplace(x, o);
	if (!fresh && o <= it->second)
		return std::nullopt;
	const int64_t before = fresh ? -1 : it->second;
	it->second = o;
	return before;
}

void PeerArrivals::kv_cache_dropped()
{
	told_step_ = -1;
	told_allreduces_ = 0;
	made_by_.clear();
}

}	// namespace protocol
