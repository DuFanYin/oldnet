// Checking the engine against llama.cpp's reference outputs (tools/dump_ref.cpp).
#pragma once
#include <string>

struct CheckOpts {
	std::string dir, model;
	int threads = 16;
	bool private_mem = false;	// load the weights as a node would
};

// The reference prompt end to end: every saved tensor of the prefill and the first decode
// steps, and the greedy tokens. Returns true if all match bit for bit.
bool check_ref(const CheckOpts &o);

// Every layer alone on llama.cpp's input for it. Returns true if all match bit for bit.
bool check_layerwise(const CheckOpts &o);
