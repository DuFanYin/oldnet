// A request's steps: how its tokens are cut into steps (the KV cache depends on which tokens are computed alone, so
// the steps are part of the request and a recomputation repeats them). The prompt's m tokens are cut into ubatches of
// 512 (llama.cpp's, as one node would), each into chunks of at most chunk_len tokens, none of one token unless its
// ubatch is one token; then every generated token but the last is a step of its own. Step i gives a token from the
// prompt's last step on: n_gen tokens, steps M - 1 .. M + n_gen - 2.
#pragma once
#include <cstdint>
#include <vector>

namespace protocol {

struct RequestSteps {
	int m = 0, chunk_len = 64, n_gen = 0;
	std::vector<int> start;		// by prompt step: the position of its first token; then m

	RequestSteps() = default;
	RequestSteps(int m_, int chunk_len_, int n_gen_);
	int M() const { return (int)start.size() - 1; }		// the prompt's steps
	int L() const { return M() + n_gen - 1; }		// all the steps
	int pos(int i) const { return i < M() ? start[i] : m + (i - M()); }
	int T(int i) const { return i < M() ? start[i + 1] - start[i] : 1; }
	bool final(int i) const { return i >= M() - 1; }	// the head runs: a token comes of it
	int end(int i) const { return pos(i) + T(i); }		// the KV cache's positions after step i
};

// the checkpoint steps of a request: its prompt's last step, then every `every` steps (0: none)
inline bool checkpoint_step(const RequestSteps &s, int every, int32_t i)
{
	return every > 0 && i >= s.M() - 1 && (i - (s.M() - 1)) % every == 0 && i < s.L();
}

// A request the group serves: of a prompt, in chunks of a token at least, for a token at least; and it fits in a node's
// KV cache of n_ctx positions, its prompt and the tokens to generate, but the last. What a requester asks and what a
// node takes as a request
inline bool fits(int prompt, int chunk_len, int n_gen, int n_ctx)
{
	return prompt >= 1 && chunk_len >= 1 && n_gen >= 1 && (int64_t)prompt + n_gen - 1 <= n_ctx;
}

}	// namespace protocol
