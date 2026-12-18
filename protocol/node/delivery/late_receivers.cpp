// The nodes and coordinators pushed to as late (late_receivers.h).
#include "protocol/node/delivery/late_receivers.h"

#include <algorithm>

namespace protocol {

std::vector<int> LateReceivers::pushed_to(const std::vector<int> &takers, uint64_t now) const
{
	std::vector<int> shown;
	for (const auto &[x, u] : push_to)
		if (now < u && std::find(takers.begin(), takers.end(), x) != takers.end())
			shown.push_back(x);
	return shown;
}

bool LateReceivers::late(int x, uint64_t now, uint64_t until)
{
	uint64_t &u = push_to[x];
	const bool fresh = now >= u;
	u = until;
	return fresh;
}

}	// namespace protocol
