// A request as one machine holding every shard computes it: its tokens, and every shard's KV cache after each step.
#pragma once
#include <cstdint>
#include <vector>

#include "simulator/cluster/world.h"

namespace simulator {

Reference reference(const World &w, uint32_t request_id, const std::vector<int32_t> &prompt, int n_gen);

}	// namespace simulator
