// Tests of the inputs that a step makes on the host (model/step/inputs.h): the rows it reads of the tables, its tokens'
// positions and causal mask, a node's experts of the router's choice.
#include "model/step/inputs.h"

#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "common/grid.h"
#include "model/hparams.h"
#include "model/shard.h"
#include "model/tables.h"
#include "tests/check.h"

using namespace model;

// N-grams of up to 3 tokens, 2 heads each for those of 2 and of 3. Token 2 ends a text.
static Hparams ple_hparams()
{
	Hparams hp{};
	hp.ple_ngram = 3;
	hp.ple_per_gram = 2;
	hp.ple_heads = 4;
	hp.ple_eos = 2;
	hp.ple_mult = { 3, 5, 9 };
	hp.ple_off = { 0, 10, 20, 30 };
	hp.ple_vocab = { 7, 5, 11, 13 };
	return hp;
}

// An n-gram reaches back to the text's start, and takes ends of text for what is before it. The rows are worked by
// hand: the xor of the products, for each head modulo its vocabulary and with its offset.
TEST(ple_rows_are_those_of_each_tokens_n_gram)
{
	const Hparams hp = ple_hparams();
	const std::vector<int32_t> tokens = { 4, 5, 2, 9 };
	const std::vector<int32_t> want = {
		6,
		11,
		29,
		37,  // 4 (2, 2): 12 ^ 10 = 6; 6 ^ 18 = 20
		6,
		12,
		29,
		39,  // 5, 4 (2): 15 ^ 20 = 27; 27 ^ 18 = 9
		3,
		11,
		24,
		37,  // 2, 5, 4: 6 ^ 25 = 31; 31 ^ 36 = 59
		3,
		12,
		23,
		33,  // 9 (2, 2), cut at the 2 before it: 27 ^ 10 = 17; 17 ^ 18 = 3
	};
	std::vector<int32_t> rows;
	ple_rows(hp, tokens, 4, rows);
	CHECK(rows == want);
	// The n-grams of a step's tokens reach back into the tokens before the step.
	ple_rows(hp, tokens, 2, rows);
	CHECK(rows == std::vector<int32_t>(want.begin() + 8, want.end()));
}

// The embeddings are read by the step's tokens, the PLE table by their n-grams.
TEST(step_rows_are_of_the_tables_that_are_there)
{
	const Hparams hp = ple_hparams();
	const std::vector<int32_t> tokens = { 4, 5, 2, 9 };
	TableInfo tables[tab_n];
	tables[tab_embd].there = tables[tab_ple].there = true;
	StepRows rows;
	step_rows(hp, tables, tokens, 3, rows);
	std::vector<int32_t> ple;
	ple_rows(hp, tokens, 3, ple);
	CHECK(rows.ids[tab_embd] == std::vector<int32_t>({ 5, 2, 9 }));
	CHECK(rows.ids[tab_ple] == ple && ple.size() == 12);
	tables[tab_ple].there = false;
	step_rows(hp, tables, tokens, 1, rows);
	CHECK(rows.ids[tab_embd] == std::vector<int32_t>({ 9 }) && rows.ids[tab_ple].empty());
	tables[tab_embd].there = false;
	tables[tab_ple].there = true;
	step_rows(hp, tables, tokens, 1, rows);
	ple_rows(hp, tokens, 1, ple);
	CHECK(rows.ids[tab_embd].empty() && rows.ids[tab_ple] == ple);
}

// It is known from the number of tokens alone, for a node that gets the rows with the step.
TEST(step_rows_bytes_is_the_size_of_the_steps_rows)
{
	const Hparams hp = ple_hparams();
	const std::vector<int32_t> tokens = { 4, 5, 2, 9, 1 };
	TableInfo tables[tab_n];
	tables[tab_embd].row_bytes = 2176;
	tables[tab_ple].row_bytes = 72;
	for (const auto &[embd, ple] : { std::pair{ true, true }, std::pair{ true, false }, std::pair{ false, true } })
		for (int token_count = 1; token_count <= 3; token_count++) {
			tables[tab_embd].there = embd;
			tables[tab_ple].there = ple;
			StepRows rows;
			step_rows(hp, tables, tokens, token_count, rows);
			const size_t bytes = rows.ids[tab_embd].size() * 2176 + rows.ids[tab_ple].size() * 72;
			CHECK(step_rows_bytes(hp, tables, token_count) == bytes && bytes > 0);
		}
}

TEST(rope_positions_and_causal_mask_are_of_the_tokens_after_those_there)
{
	common::Grid<int32_t> positions(1, 9, 7);  // what a step before left
	rope_positions(5, 2, positions);
	CHECK(positions == common::Grid<int32_t>({ 5, 6, 5, 6, 5, 6, 0, 0 }, 2));
	const ggml_fp16_t open = ggml_fp32_to_fp16(0.0f), shut = ggml_fp32_to_fp16(-INFINITY);
	common::Grid<ggml_fp16_t> mask(3, 3, open);
	causal_mask(1, 2, 4, mask);
	CHECK(mask == common::Grid<ggml_fp16_t>({ open, open, shut, shut, open, open, open, shut }, 4));
}

// The node holds the experts 4 to 7. The second token uses one of them, and is given another that the first one uses,
// with no weight.
TEST(local_experts_are_the_nodes_of_each_tokens_choice)
{
	ModelShard shard;
	shard.e_lo = 4;
	shard.n_exp = 4;
	const common::Grid<int32_t> chosen({ 6, 1, 5, 0, 2, 7 }, 3);
	const common::Grid<float> weights({ 0.5f, 0.3f, 0.2f, 0.6f, 0.3f, 0.1f }, 3);
	common::Grid<int32_t> ids;
	common::Grid<float> own_weights;
	CHECK(local_experts(shard, chosen, weights, ids, own_weights) == 2);
	CHECK(ids == common::Grid<int32_t>({ 2, 1, 3, 1 }, 2));
	CHECK(own_weights == common::Grid<float>({ 0.5f, 0.2f, 0.1f, 0 }, 2));
	CHECK(local_experts(shard, common::Grid<int32_t>({ 0, 3 }, 2), common::Grid<float>({ 0.5f, 0.5f }, 2), ids,
		      own_weights) == 0);
	CHECK(ids.entries().empty() && own_weights.entries().empty());
}
