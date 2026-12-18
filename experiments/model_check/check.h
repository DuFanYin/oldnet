// Checking the engine against llama.cpp's reference outputs (experiments/dump_ref.cpp).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "protocol/settings.h"

struct CheckOptions {
	std::string dir, model;
	int threads = 16;
	bool private_mem = false;	// load the weights as a node would
	int split = 0;			// check_split: nodes per layer
	std::string routes_out;		// check_split: write every step's routing here: per step int32 T, then per
					// layer int32 [n_used, T], the router's experts of each token
	// gen_split: where the tokens go, the requests' prompts, their chunks' length (the
	// protocol's default), the tokens to generate
	std::string gen;
	std::vector<std::vector<int32_t>> prompts;
	int chunk_len = protocol::Settings().chunk_len, n_gen = 32;
	bool reload = false;		// gen_split: every node's state saved and taken on anew after every step
	double graph_cap_mib = -1;	// gen_split: the nodes' Runners' cap on the graphs they keep (runner.h);
					// below 0 its default
	int yield = 0;			// gen_split: every step lets its node go mid-graph after every this many ops
	bool hashes = false;		// gen_split: each generated token printed with its logits' hash
};

// The reference prompt end to end: every saved tensor of the prefill and the first decode
// steps, and the greedy tokens. Returns true if all match bit for bit.
bool check_ref(const CheckOptions &o);

// Every layer alone on llama.cpp's input for it. Returns true if all match bit for bit.
bool check_layerwise(const CheckOptions &o);

// The reference prompt with every layer split over o.split nodes in one process (a thread each,
// their partial results summed in memory in rank order), fed llama.cpp's tokens. Reports the
// greedy tokens, the logits of the prefill and the first decode steps, and the top 5 logits of
// every step against llama.cpp's. Passes if the nodes' hidden states are identical at every step
// and, with split 1, everything matches bit for bit. Above 1 the sums are added in another order
// and the model turns that rounding into logits some 10% apart, as it does a 1e-5 change of its
// input unsplit; correctness is check_split_layerwise's.
bool check_split(const CheckOptions &o);

// Every layer alone on llama.cpp's input for it, split over o.split nodes (bit for bit with split 1).
// Rounding keeps a typical layer near 1e-7; a token whose input to a quantized product sits on a
// rounding boundary moves its layer up to about 1e-3; a wrong share of a tensor moves every layer
// of its kind by 1e-2 and more. True if the nodes agree, the median of each kind of layer is within
// 1e-6 and every layer within 1e-2. Tokens routed to other experts than llama.cpp's are reported
// (the reference's ffn_moe_probs, dump-ref's default since 12-08).
bool check_split_layerwise(const CheckOptions &o);

// The tokens the nodes of a run must give (runtime/), written to o.gen (".<i>" after it for
// the i-th of several requests): see check.cpp.
bool gen_split(const CheckOptions &o);
