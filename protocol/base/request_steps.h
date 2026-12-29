// How a request's tokens are divided into steps. The bits of the KV cache depend on which tokens were computed
// together, so a replay must divide them the same way.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/base/layout.h"

namespace protocol {

// The prompt is cut into ubatches of 512 tokens, as llama.cpp cuts it, and each ubatch into chunks, a step each. A
// chunk has at most chunk_len tokens, and 3 where chunk_len is 2 and a single token would remain. No chunk has a single
// token unless its ubatch does, because ggml gives one row other bits than several. A chunk_len below 2 counts as 2.
// After the prompt, every generated token but the last is a step of its own.
struct RequestSteps {
	int prompt_tokens = 0, chunk_len = 64, n_gen = 0;
	IndexedVector<int> chunk_starts;  // by prompt step: its first token's position; then prompt_tokens

	RequestSteps() = default;
	RequestSteps(int prompt_length, int chunk_length, int generation_length);
	int prompt_step_count() const { return chunk_starts.size() - 1; }
	int step_count() const { return prompt_step_count() + n_gen - 1; }
	int first_position(int step) const
	{
		return step < prompt_step_count() ? chunk_starts[step] : prompt_tokens + (step - prompt_step_count());
	}
	int token_count(int step) const
	{
		return step < prompt_step_count() ? chunk_starts[step + 1] - chunk_starts[step] : 1;
	}
	bool yields_token(int step) const { return step >= prompt_step_count() - 1; }  // the head runs
	// How many KV cache positions are filled after the step.
	int end_position(int step) const { return first_position(step) + token_count(step); }
};

// Whether the group serves such a request. The last generated token is never fed back, so it needs no position in the
// KV cache. Requesters and nodes both refuse a request that does not fit.
inline bool request_fits(int prompt_length, int chunk_length, int n_gen, int n_ctx)
{
	return prompt_length >= 1 && chunk_length >= 1 && n_gen >= 1 &&
		static_cast<int64_t>(prompt_length) + n_gen - 1 <= n_ctx;
}

}  // namespace protocol
