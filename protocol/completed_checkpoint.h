// A request's checkpoints that a recomputation may start from (CheckpointRetention; docs/protocol.md, "Checkpoints"): the
// completed checkpoint and those after it (one of them may become the completed one), and the attempt's start. The others go (Drop).
// The coordinator tells the completed checkpoint in its polls, and it only rises; the attempt carries its start (make_attempt).
#pragma once
#include <climits>
#include <cstdint>

#include "protocol/msg.h"

namespace protocol {

struct CheckpointRetention {
	int32_t completed = INT32_MAX;	// the completed checkpoint (INT32_MAX, with no start: none is kept, the request over)
	int32_t start = no_step;	// the attempt's start
	bool retains(int32_t step) const { return step >= completed || step == start; }
};

}	// namespace protocol
