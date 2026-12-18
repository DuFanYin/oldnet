// A request's KV cache across faults, at this node (kv_cache_source.h).
#include "protocol/node/kv_cache/kv_cache_source.h"

#include <algorithm>


namespace protocol {

// ---- KvCacheSource

std::vector<int> KvCacheSource::locations(const ValueName &n, const NodeContext &node, int32_t start) const
{
	std::vector<int> out = node.directory.checkpoint_sources(n.at);
	if (n.at == node.shard && n.step == start)
		for (int x : told_)
			if (std::find(out.begin(), out.end(), x) == out.end())
				out.push_back(x);
	return out;
}

void KvCacheSource::locations_told(const std::vector<int> &locations, int N)
{
	told_.clear();
	for (int x : locations)
		if (x >= 0 && x < N)
			told_.push_back(x);
}

}	// namespace protocol
