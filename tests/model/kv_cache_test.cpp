// Tests of a KV cache saved and loaded (model/kv_cache.h): a node that loads another's goes on with the same bits.
#include "model/kv_cache.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "common/numbers.h"
#include "experiments/stand_ins.h"
#include "ggml.h"
#include "model/shard.h"
#include "tests/check.h"
#include "tests/model/logged_steps.h"
#include "tests/model/tiny_model.h"

using namespace model;

namespace {

constexpr int stage_count = 3, P = 2, n_ctx = 64;

ShardSpec spec_of(int stage, int rank = 1)
{
	return shard_spec(Stages{ { 0, 2, 4, 6 }, { .ple = true } }, P, stage, rank, TinyModel::vocab);
}

// A prompt of 27 tokens in chunks of 8, then a token a step, as far as the KV cache goes. Saved: inside the prompt, as
// it ends (in the middle of a block of the indexer's keys), while decoding.
constexpr int prompt_length = 27, chunk_length = 8;
constexpr size_t saved_after[] = { 1, 3, 17 };

// The request on the first node of the shard, and what it saved after each step.
struct FirstNode {
	ShardNode node;
	std::vector<LoggedStep> logs;
	std::vector<std::vector<char>> saved;

	FirstNode(const std::string &path, int stage)
		: node(path, spec_of(stage), n_ctx)
	{
		const std::vector<int32_t> tokens = experiments::stand_in_tokens(n_ctx, TinyModel::vocab);
		const int64_t floats = stage_output_floats(node.model.hp, P);
		const std::vector<float> hidden_state = experiments::stand_in_hidden_state(floats * n_ctx);
		for (int at = 0; at < n_ctx;) {
			const int count = at < prompt_length ? std::min(chunk_length, prompt_length - at) : 1;
			LoggedStep &step = logs.emplace_back();
			step.tokens.assign(tokens.begin() + at, tokens.begin() + at + count);
			if (stage > 0)
				step.stage_input.assign(hidden_state.begin() + floats * at,
					hidden_state.begin() + floats * (at + count));
			at += count;
		}
		experiments::StandInCommunicator others(P);
		for (size_t i = 0; i < logs.size(); i++) {
			node.compute(logs, i, others);
			saved.push_back(node.kv_cache.save());
		}
	}
};

// Computes the steps after `step` on the node, whose KV cache is as after it. What differs from the first node's.
std::optional<std::string> go_on(ShardNode &node, const FirstNode &first, size_t step)
{
	if (const std::optional<std::string> difference = replay(node, first.logs, step + 1, first.logs.size()))
		return difference;
	return find_tensor_difference(first.node.kv_cache, node.kv_cache);
}

}  // namespace

TEST(kv_cache_saves_what_its_steps_filled)
{
	const TinyModelOfAllKinds tiny;
	constexpr size_t recurrent = 2 * (32 * 32 * 2 + 3 * (2 * 32 + 32 * 2)) * sizeof(float);  // of two layers
	constexpr size_t history = 3 * 2 * 128 * sizeof(float), cell = 3 * 32 * 2, block = 32 * 2;
	for (int stage = 0; stage < stage_count; stage++) {
		const FirstNode first(tiny.path, stage);
		size_t n = 0;
		for (size_t i = 0; i < first.logs.size(); i++) {
			n += first.logs[i].tokens.size();
			const size_t state = stage == 0 ? recurrent + history
				: stage == 1            ? recurrent / 2 + cell * n + block * (n / 4)
							: recurrent;
			CHECK_EQ(first.saved[i].size(), 32 + 4 * n + state);
			CHECK_EQ(first.saved[i].size(), first.node.kv_cache.saved_bytes(common::narrow<int>(n)));
		}
	}
}

TEST(kv_cache_loaded_goes_on_bit_for_bit_on_the_same_node_and_on_another)
{
	const TinyModelOfAllKinds tiny;
	for (int stage = 0; stage < stage_count; stage++) {
		FirstNode first(tiny.path, stage);
		for (const size_t step : saved_after) {
			ShardNode another(tiny.path, spec_of(stage), n_ctx);  // it has computed nothing
			CHECK(another.kv_cache.load(first.saved[step]));
			CHECK_EQ(go_on(another, first, step), std::nullopt,
				std::format("stage {} step {}", stage, step));
			// its KV cache has the later steps too
			CHECK(first.node.kv_cache.load(first.saved[step]));
			ShardNode loaded(tiny.path, spec_of(stage), n_ctx);
			CHECK(loaded.kv_cache.load(first.saved[step]));
			CHECK_EQ(find_tensor_difference(loaded.kv_cache, first.node.kv_cache), std::nullopt);
			CHECK_EQ(replay(first.node, first.logs, step + 1, first.logs.size()), std::nullopt);
			CHECK(first.node.kv_cache.save() == first.saved.back());
		}
	}
}

// Loading is as good as replaying: after every step the two states are the same bytes.
TEST(kv_cache_of_a_node_that_replays_is_the_first_nodes_after_every_step)
{
	const TinyModelOfAllKinds tiny;
	for (int stage = 0; stage < stage_count; stage++) {
		const FirstNode first(tiny.path, stage);
		ShardNode another(tiny.path, spec_of(stage), n_ctx);
		for (size_t i = 0; i < first.logs.size(); i++) {
			CHECK_EQ(replay(another, first.logs, i, i + 1), std::nullopt);
			CHECK(another.kv_cache.save() == first.saved[i], std::format("stage {} step {}", stage, i));
		}
	}
}

// The comparison above sees each tensor, and a step too many. (Three cells of the attention layer's last block are
// filled then: its raw index keys are read again as the block is completed.)
TEST(kv_cache_loaded_wrongly_gives_other_values)
{
	const TinyModelOfAllKinds tiny;
	for (int stage = 0; stage < stage_count; stage++) {
		const FirstNode first(tiny.path, stage);
		const size_t step = saved_after[1], end = first.logs.size();
		ShardNode another(tiny.path, spec_of(stage), 2 * n_ctx);
		int number = 0;
		for (ggml_tensor *t = ggml_get_first_tensor(another.kv_cache.ctx); t;
			t = ggml_get_next_tensor(another.kv_cache.ctx, t), number++) {
			CHECK(another.kv_cache.load(first.saved[step]));
			memset(t->data, 0, ggml_nbytes(t));
			CHECK(replay(another, first.logs, step + 1, end).has_value(),
				std::format("stage {} tensor {}", stage, number));
		}
		CHECK(number > 0);
		CHECK(another.kv_cache.load(first.saved[step]));
		CHECK_EQ(replay(another, first.logs, step + 1, step + 2), std::nullopt);
		CHECK(replay(another, first.logs, step + 1, end).has_value(), std::format("stage {}", stage));
	}
}

TEST(kv_cache_refuses_what_is_not_its_shards)
{
	const TinyModelOfAllKinds tiny;
	const FirstNode first(tiny.path, 1);
	const std::vector<char> &saved = first.saved[3];
	ShardNode same(tiny.path, spec_of(1), n_ctx), other_rank(tiny.path, spec_of(1, 0), n_ctx),
		other_stage(tiny.path, spec_of(2), n_ctx), larger(tiny.path, spec_of(1), 2 * kv_cache_cell_multiple);
	CHECK(!other_rank.kv_cache.load(saved) && !other_stage.kv_cache.load(saved) && !larger.kv_cache.load(saved));
	CHECK(same.kv_cache.load(saved));
	CHECK(!same.kv_cache.load({}) && !same.kv_cache.load(std::span(saved).first(saved.size() - 1)));
	std::vector<char> no_kv_cache = saved;
	no_kv_cache[0]++;
	CHECK(!same.kv_cache.load(no_kv_cache));
	CHECK(same.kv_cache.save() == saved);
}
