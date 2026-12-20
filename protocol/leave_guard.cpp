// Assign's guard (leave_guard.h).
#include "protocol/leave_guard.h"

#include <algorithm>

namespace protocol {

bool LeaveGuard::must_stay(int n) const
{
	return n == lowest_ready || std::any_of(farthest.begin(), farthest.end(), [n](const NodeProgress &k) { return k.node == n; });
}

LeaveGuard leave_guard(const std::vector<NodeProgress> &can_progress_nodes, const std::vector<int> &ready, const std::vector<int> &loading)
{
	LeaveGuard out;
	for (const NodeProgress &g : can_progress_nodes) {
		auto k = std::find_if(out.farthest.begin(), out.farthest.end(), [&](const NodeProgress &x) { return x.request_id == g.request_id; });
		if (k == out.farthest.end())
			out.farthest.push_back(g);
		else if (farther(g, *k))
			*k = g;
	}
	if (out.farthest.empty())
		for (const std::vector<int> *list : { &ready, &loading })
			if (out.lowest_ready < 0 && !list->empty())
				out.lowest_ready = *std::min_element(list->begin(), list->end());
	return out;
}

}	// namespace protocol
