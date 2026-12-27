// How a request's tokens are divided into steps. The division is part of the request: the KV cache depends on which
// tokens were computed together, so a replay must repeat it.
#pragma once
#include <cstdint>
#include <vector>

namespace protocol {

// The prompt is cut into ubatches of 512 tokens, as llama.cpp does on a single machine, and each ubatch into chunks of
// at most chunk_len tokens. Each chunk is a step. A chunk of one token would get other bits than llama.cpp's: ggml adds
// in another order when it multiplies one row than when it multiplies several. So a chunk has a single token only if
// its ubatch does. chunk_len is therefore at least 2, and with 2 a chunk may have 3 tokens. After the prompt, every
// generated token but the last is a step of its own. The prompt's last step and every step after it yield one token
// each.
struct RequestSteps {
	int prompt_tokens = 0, chunk_len = 64, n_gen = 0;
	std::vector<int> chunk_starts;  // by prompt step: its first token's position; then prompt_tokens

	RequestSteps() = default;
	RequestSteps(int prompt_length, int chunk_length, int n_gen);
	int prompt_step_count() const { return (int)chunk_starts.size() - 1; }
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
// KV cache. The requester checks this before it asks, a node before it accepts a request.
inline bool request_fits(int prompt_length, int chunk_length, int n_gen, int n_ctx)
{
	return prompt_length >= 1 && chunk_length >= 1 && n_gen >= 1 && (int64_t)prompt_length + n_gen - 1 <= n_ctx;
}

}  // namespace protocol
