// A request's state across faults, at this node (state_recovery.h).
#include "protocol/node/kv_cache/state_recovery.h"

#include <algorithm>

using namespace base;

namespace protocol {

// ---- StateRecovery

std::vector<int> StateRecovery::holders(const ValueName &n, const NodeFacts &node, int32_t start) const
{
	std::vector<int> out = node.directory.checkpoint_holders(n.at);
	if (n.at == node.shard && n.step == start)
		for (int x : told_)
			if (std::find(out.begin(), out.end(), x) == out.end())
				out.push_back(x);
	return out;
}

void StateRecovery::holders_told(const std::vector<int> &holders, int N)
{
	told_.clear();
	for (int x : holders)
		if (x >= 0 && x < N)
			told_.push_back(x);
}

}	// namespace protocol
