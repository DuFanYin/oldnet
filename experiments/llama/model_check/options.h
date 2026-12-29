// What model-check was asked for.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "common/indexed_vector.h"
#include "model/shard.h"
#include "protocol/base/settings.h"

namespace experiments {

struct CheckOptions {
	std::string dir, model;
	int threads = 16;
	int split = 0;         // nodes a stage
	model::Splits splits;  // ... and what of a layer is split over them besides the heads and experts
	// gen_split: where the tokens go, the requests' prompts, their chunks' length (the
	// protocol's default), the tokens to generate
	std::string gen;
	common::IndexedVector<std::vector<int32_t>> prompts;
	int chunk_len = protocol::Settings().chunk_len, n_gen = 32;
	double graph_cap_mib = -1;  // gen_split: the nodes' Runners' cap on the graphs they keep (runner.h);
				    // below 0 its default
	int yield = 0;              // gen_split: every step yields its node's CPU mid-graph after every this many ops
	std::vector<int> division;  // the hashes (hashes.h): the first layers of the stages after the first, rising
};

}  // namespace experiments
