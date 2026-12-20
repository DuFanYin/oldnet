// Assign's guard (the integrated model's LeaveOK, Rank, Before): who stays on a shard when another node of it would
// leave, one rule for the coordinator that assigns (Assignments::possible_moves) and for a node that would take a
// coordinator's role over (Assignment::spare), from how far the nodes' KV caches are (NodeProgress, as the records and
// the polls carry it: msg.h).
#pragma once
#include <vector>

#include "protocol/msg.h"

namespace protocol {

// Assign's one order of how far nodes' KV caches of a request are: a is farther on than b: a later attempt; in the same
// attempt more steps done; as many and a lower node number.
inline bool farther(const NodeProgress &a, const NodeProgress &b)
{
	if (a.attempt != b.attempt)
		return a.attempt > b.attempt;
	if (a.done != b.done)
		return a.done > b.done;
	return a.node < b.node;
}
// Assign's guard, who stays on a shard, one rule for the coordinator that assigns (Assignments::possible_moves) and for a
// node that would take a coordinator's role over (Assignment::spare): for each request some of the shard's nodes hold a KV cache
// that can progress of (one for each such node and request), the farthest of those (farther), which is what an
// assignment tells the leaving node it leaves its KV cache to (farthest); with none, the lowest-numbered of the shard's ready nodes, or
// of its loading ones when none is ready (lowest). Every other node of the shard can leave it.
struct LeaveGuard {
	std::vector<NodeProgress> farthest;
	int lowest_ready = -1;
	bool must_stay(int n) const;
};
LeaveGuard leave_guard(const std::vector<NodeProgress> &can_progress_nodes, const std::vector<int> &ready, const std::vector<int> &loading);

}	// namespace protocol
