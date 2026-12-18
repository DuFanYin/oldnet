// What came straight from the other nodes in a request (peer_arrivals.h).
#include "protocol/node/membership/peer_arrivals.h"

#include <algorithm>

namespace protocol {

bool PeerArrivals::passed(int x, const ValueName &n, const Directory &directory, const ValueRoles &r) const
{
	auto it = made_by_.find(x);
	const int64_t o = r.order(n);
	return it != made_by_.end() && o >= 0 && o < it->second && r.makes(directory[x].shard, n);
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
