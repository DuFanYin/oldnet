#include "simulator/model/reference.h"

#include "protocol/base/names.h"
#include "simulator/model/fake_model.h"
#include "simulator/model/fake_values.h"

using namespace protocol;

namespace simulator {

namespace {

// What a step takes from the sum at one of its all-reduces (digest_of_sum). It is worked out from the KV caches,
// without making the bytes of the partial sums. The compute side does make them, so this checks it.
uint64_t digest_from_partial_sums(const Layout &layout, int stage, const std::vector<uint64_t> &kv_caches,
	uint64_t running_hash, int allreduce, const AllreduceBytes &bytes_per_token, int token_count)
{
	const size_t own = bytes_per_token.own * token_count, added = bytes_per_token.added * token_count;
	std::vector<uint64_t> partial_sums;  // by rank
	for (int rank = 0; rank < layout.P; rank++)
		partial_sums.push_back(partial_sum_hash(kv_caches[layout.shard(stage, rank)], running_hash, allreduce));
	uint64_t sum = 0;
	if (own)
		for (const uint64_t partial_sum : partial_sums)
			sum = mix64(sum, truncated_hash(mix64(partial_sum, own_salt), own));
	for (int slice = 0; slice < layout.P; slice++) {
		uint64_t slice_of_sum = 0;
		for (const uint64_t partial_sum : partial_sums)
			slice_of_sum = mix64(slice_of_sum, digest_of_slice(partial_sum, added, slice, layout.P));
		sum = mix64(sum, truncated_hash(slice_of_sum, slice_range(added, slice, layout.P).size));
	}
	return sum;
}

// The token of a step: the best of all shards' head rows.
int32_t best_token(uint64_t head_input_digest, int shard_count, int vocab_size)
{
	LocalArgmax best{ no_token, -1 };
	for (int shard = 0; shard < shard_count; shard++) {
		const LocalArgmax best_of_shard = fake_argmax(head_input_digest, shard, shard_count, vocab_size);
		if (is_better(best_of_shard, best))
			best = best_of_shard;
	}
	return best.token;
}

}  // namespace

Reference compute_reference(const ModelOnLayout &model, uint32_t request, const std::vector<int32_t> &prompt, int n_gen)
{
	const Layout &layout = model.layout;
	Reference reference;
	reference.n_gen = n_gen;
	reference.steps = RequestSteps((int)prompt.size(), model.settings.chunk_len, n_gen);
	std::vector<uint64_t> kv_caches(layout.S);  // by shard
	for (int shard = 0; shard < layout.S; shard++)
		kv_caches[shard] = empty_kv_cache_hash(shard, request);
	for (int32_t step = 0; step <= reference.last_step(); step++) {
		const int position = reference.steps.first_position(step),
			  token_count = reference.steps.token_count(step);
		std::vector<int32_t> tokens;
		if (step < reference.steps.prompt_step_count())
			tokens.assign(prompt.begin() + position, prompt.begin() + position + token_count);
		else
			tokens = { reference.tokens.back() };
		uint64_t hidden_digest = 0;  // of the output of the stage before
		uint64_t handoff_sum = 0;    // what the step takes from the handoff of the stage before
		for (int stage = 0; stage < layout.G; stage++) {
			const ModelShape::StageShape &stage_shape = model.shape.stages[(size_t)stage];
			uint64_t running_hash = step_input_hash(position, tokens, hidden_digest);
			if (layout.P < 2)
				running_hash = mix64(running_hash, kv_caches[layout.shard(stage, 0)]);
			if (model.waits_for_handoff(stage))
				running_hash = mix64(running_hash, handoff_sum);
			for (int allreduce = 0; allreduce < model.stage_allreduce_count(stage); allreduce++)
				running_hash = mix64(running_hash,
					digest_from_partial_sums(layout, stage, kv_caches, running_hash, allreduce,
						stage_shape.allreduces[(size_t)allreduce], token_count));
			if (model.hands_off_last_sum(stage))
				handoff_sum = digest_from_partial_sums(layout, stage, kv_caches, running_hash,
					handoff_allreduce, stage_shape.handoff, token_count);
			if (stage == layout.G - 1 && reference.steps.yields_token(step)) {
				const uint64_t head_input_digest = digest_of_value(
					head_input_hash(running_hash), model.fake_model.head_input_bytes_per_token);
				reference.tokens.push_back(
					best_token(head_input_digest, layout.S, model.fake_model.vocab_size));
			}
			for (int rank = 0; rank < layout.P; rank++) {
				uint64_t &kv_cache = kv_caches[layout.shard(stage, rank)];
				kv_cache = next_kv_cache_hash(kv_cache, running_hash);
			}
			hidden_digest = digest_of_value(
				hidden_state_hash(running_hash), model.output_bytes_per_token() * token_count);
		}
		reference.kv_cache_hashes.push_back(kv_caches);
	}
	return reference;
}

}  // namespace simulator
