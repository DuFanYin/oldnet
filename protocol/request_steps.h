// A request's steps: how its tokens are cut into steps (the state depends on which tokens are computed
// alone, so the steps are part of the request and a recomputation repeats them).
// The prompt's m tokens are cut into ubatches of 512 (llama.cpp's, as one node would), each into chunks of
// at most chunk_len tokens, none of one token unless its ubatch is one token; then every generated
// token is a step of its own.
#pragma once
#include <cstdint>
#include <vector>

namespace protocol {

struct RequestSteps {
	int m = 0, chunk_len = 64;
	std::vector<int> start;		// by prompt step: the position of its first token; then m

	RequestSteps() = default;
	RequestSteps(int m_, int chunk_len_);
	int M() const { return (int)start.size() - 1; }	// the prompt's steps
	int pos(int i) const { return i < M() ? start[i] : m + (i - M()); }
	int T(int i) const { return i < M() ? start[i + 1] - start[i] : 1; }
	bool final(int i) const { return i >= M() - 1; }	// the head runs: a token comes of it
};

}	// namespace protocol
