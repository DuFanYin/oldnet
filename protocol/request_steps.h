// A request's steps: how its tokens are cut into steps (the state depends on which tokens are computed
// alone, so the steps are part of the request and a recomputation repeats them).
// The prompt's m tokens are cut into ubatches of 512 (llama.cpp's, as one node would), each into chunks of
// at most chunk_len tokens, none of one token unless its ubatch is one token; then every generated
// token is a step of its own.
#pragma once
#include <algorithm>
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

// The kept line (docs/protocol.md, "Where a shard's state comes from"): with the last stage at step `top`, the first
// step whose values, and every later step's up to `top`, the nodes that made them still keep (Keep: a value of a
// prompt's chunk, a step before M, while the last stage is less than chunks_kept steps beyond it; of a token, less than
// steps_kept). A shard's state after step c, c + 1 before the line, cannot go on by itself: the rest of the request has
// done the steps after it, and nobody makes their values again. M < 0, the prompt's steps not known: by the longer of
// the two, so that no state that may go on is ruled out.
inline int32_t kept_from(int32_t top, int32_t M, int chunks_kept, int steps_kept)
{
	const int64_t t = top, chunks = t - chunks_kept + 1, tokens = t - steps_kept + 1;
	int64_t line;
	if (M < 0)
		line = t - std::max(chunks_kept, steps_kept) + 1;
	else if (t < M)		// in the prompt: its chunks alone
		line = chunks;
	else if (tokens > M)	// the tokens' first values gone: the chunks' before them too
		line = tokens;
	else
		line = std::min<int64_t>(chunks, M);
	return (int32_t)std::clamp<int64_t>(line, INT32_MIN, INT32_MAX);
}

}	// namespace protocol
