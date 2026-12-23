// Checking the engine against llama.cpp's reference outputs (experiments/llama/dump_ref.cpp).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "model/shard.h"
#include "protocol/base/settings.h"

namespace experiments {

struct CheckOptions {
	std::string dir, model;
	int threads = 16;
	bool private_mem = false;	// load the weights as a node would
	int split = 0;			// check_split: nodes per layer
	model::Splits splits;		// ... and what of a layer is split over them besides the heads and experts
	// gen_split: where the tokens go, the requests' prompts, their chunks' length (the
	// protocol's default), the tokens to generate
	std::string gen;
	std::vector<std::vector<int32_t>> prompts;
	int chunk_len = protocol::Settings().chunk_len, n_gen = 32;
	bool reload = false;		// gen_split: every node's state saved and taken on anew after every step
	double graph_cap_mib = -1;	// gen_split: the nodes' Runners' cap on the graphs they keep (runner.h);
					// below 0 its default
	int yield = 0;			// gen_split: every step lets its node go mid-graph after every this many ops
};

// The reference prompt end to end: every saved tensor of the prefill and the first decode
// steps, and the greedy tokens. Returns true if all match bit for bit.
bool check_ref(const CheckOptions &o);

// Every layer alone on llama.cpp's input for it. Returns true if all match bit for bit.
bool check_layerwise(const CheckOptions &o);
// The reference prompt with every layer split over o.split nodes in one process (a thread each,
// their partial results summed in memory in rank order), fed llama.cpp's tokens. Reports the
// tokens and logits against llama.cpp's. Passes if the nodes' hidden states are identical at every step
// and, with split 1, everything matches bit for bit.
// input unsplit; correctness is check_split_layerwise's.
bool check_split(const CheckOptions &o);
// Every layer alone on llama.cpp's input for it, split over o.split nodes (bit for bit with split 1).
// True if the nodes agree, the median of each kind of layer is within 1e-6 and every layer within 1e-2.
// (by the reference's ffn_moe_probs, which dump-ref saves by default).
bool check_split_layerwise(const CheckOptions &o);

// The tokens the nodes of a run must give (runtime/), written to o.gen (".<i>" after it for
// the i-th of several requests): see check.cpp.
bool gen_split(const CheckOptions &o);

}	// namespace experiments
