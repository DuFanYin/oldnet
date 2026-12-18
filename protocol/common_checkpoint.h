// A request's checkpoints that a recomputation may start from (CheckpointsKept; docs/protocol.md, "Checkpoints"): the
// common checkpoint and those after it (one of them may become common), and the attempt's start. The others go (Drop).
// The client tells the common checkpoint in its polls, and it only rises; the attempt carries its start (make_attempt).
#pragma once
#include <climits>
#include <cstdint>

#include "protocol/msg.h"

namespace protocol {

struct CheckpointsKept {
	int32_t common = INT32_MAX;	// the common checkpoint (INT32_MAX, with no start: none is kept, the request over)
	int32_t start = NO_STATE;	// the attempt's start
	bool keeps(int32_t step) const { return step >= common || step == start; }
};

}	// namespace protocol
