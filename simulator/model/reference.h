// A request as one machine holding every shard computes it: its tokens, and every shard's KV cache after each step.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/base/request_steps.h"
#include "simulator/model/model_on_layout.h"

namespace simulator {

struct Reference {				// a request computed in one place
	int n_gen = 0;
	protocol::RequestSteps steps;
	std::vector<int32_t> tokens;
	std::vector<std::vector<uint64_t>> kv_cache_hash;	// by step, by shard: after it
	int32_t last() const { return steps.M() + n_gen - 2; }
};

Reference reference(const ModelOnLayout &model, uint32_t request, const std::vector<int32_t> &prompt, int n_gen);

}	// namespace simulator
