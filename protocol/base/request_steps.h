// How a request's tokens are divided into steps. The division is part of the request: the KV cache depends on which
// tokens were computed together, so a replay repeats it.
#pragma once
#include <cstdint>
#include <vector>

namespace protocol {

// The prompt's m tokens are cut into ubatches of 512 (llama.cpp's, as a single node would), each ubatch into chunks of
// at most chunk_len tokens, none of a single token unless its ubatch is one token; each chunk is a step. Then every
// generated token but the last is a step of its own. Steps M - 1 .. M + n_gen - 2 each yield a token: n_gen tokens, the
// first from the prompt's last step.
struct RequestSteps {
	int m = 0, chunk_len = 64, n_gen = 0;
	std::vector<int> start;		// by prompt step: the position of its first token; one more entry, m

	RequestSteps() = default;
	RequestSteps(int m_, int chunk_len_, int n_gen_);
	int M() const { return (int)start.size() - 1; }		// number of prompt steps
	int L() const { return M() + n_gen - 1; }		// number of steps in all
	int pos(int i) const { return i < M() ? start[i] : m + (i - M()); }
	int T(int i) const { return i < M() ? start[i + 1] - start[i] : 1; }
	bool final(int i) const { return i >= M() - 1; }	// the head runs: the step yields a token
	int end(int i) const { return pos(i) + T(i); }		// KV cache positions filled after step i
};

// Whether the group serves such a request: a prompt, chunks and output of at least one token each, and the prompt plus
// every generated token but the last (which is never fed back) within the KV cache's n_ctx positions. The requester
// applies it before asking, a node before accepting a request.
inline bool fits(int prompt, int chunk_len, int n_gen, int n_ctx)
{
	return prompt >= 1 && chunk_len >= 1 && n_gen >= 1 && (int64_t)prompt + n_gen - 1 <= n_ctx;
}

}	// namespace protocol
