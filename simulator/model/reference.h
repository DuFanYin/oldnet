// A request computed as on one device that holds every shard: its tokens, and the KV cache of every shard after each
// step. A run's nodes and requesters are checked against it.
#pragma once
#include <cstdint>
#include <vector>

#include "common/indexed_vector.h"
#include "protocol/base/request_steps.h"
#include "simulator/model/model_on_layout.h"

namespace simulator {

struct Reference {
	int n_gen = 0;
	protocol::RequestSteps steps;
	common::IndexedVector<int32_t> tokens;
	common::IndexedVector<common::IndexedVector<uint64_t>>
		kv_cache_hashes;  // by step, then by shard: after that step
	int32_t last_step() const { return steps.prompt_step_count() + n_gen - 2; }
};

Reference compute_reference(
	const ModelOnLayout &model, uint32_t request, const std::vector<int32_t> &prompt, int n_gen);

}  // namespace simulator
