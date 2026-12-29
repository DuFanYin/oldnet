#include "protocol/base/request_steps.h"

#include <algorithm>

namespace protocol {

RequestSteps::RequestSteps(int prompt_length, int chunk_length, int generation_length)
	: prompt_tokens(prompt_length),
	  chunk_len(std::max(2, chunk_length)),
	  n_gen(generation_length)
{
	constexpr int llama_ubatch_tokens = 512;
	for (int ubatch_start = 0; ubatch_start < prompt_tokens; ubatch_start += llama_ubatch_tokens) {
		const int ubatch_end = std::min(ubatch_start + llama_ubatch_tokens, prompt_tokens);
		int tokens = 0;
		for (int position = ubatch_start; position < ubatch_end; position += tokens) {
			const int remaining = ubatch_end - position;
			tokens = std::min(chunk_len, remaining);
			// A single token would remain as the next chunk. Leave it one of this chunk's tokens, or take
			// it in if this chunk has only two.
			if (remaining - tokens == 1)
				tokens = tokens > 2 ? tokens - 1 : tokens + 1;
			chunk_starts.push_back(position);
		}
	}
	chunk_starts.push_back(prompt_tokens);
}

}  // namespace protocol
