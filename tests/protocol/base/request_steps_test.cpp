// Tests of a request's steps (protocol/base/request_steps.h).
#include <algorithm>
#include <vector>

#include "protocol/base/request_steps.h"
#include "tests/check.h"

using namespace protocol;

static std::vector<int> prompt_step_lengths(const RequestSteps &steps)
{
	std::vector<int> lengths;
	for (int step = 0; step < steps.prompt_step_count(); step++)
		lengths.push_back(steps.token_count(step));
	return lengths;
}

// The steps depend only on the prompt's length and the chunk length, so a node that replays its log repeats them. The
// lengths are pinned here so that a change is noticed. The prompt is cut into ubatches of 512 tokens, as the reference
// computes them, and each ubatch into chunks. A chunk has a single token only if its ubatch does: the KV cache depends
// on which tokens are computed together.
TEST(request_steps_cut_a_prompt_into_chunks)
{
	CHECK(prompt_step_lengths(RequestSteps(20, 64, 1)) == (std::vector<int>{ 20 }));
	CHECK(prompt_step_lengths(RequestSteps(64, 64, 1)) == (std::vector<int>{ 64 }));
	CHECK(prompt_step_lengths(RequestSteps(65, 64, 1)) == (std::vector<int>{ 63, 2 }));  // never a single token
	CHECK(prompt_step_lengths(RequestSteps(129, 64, 1)) == (std::vector<int>{ 64, 63, 2 }));
	CHECK(prompt_step_lengths(RequestSteps(1, 64, 1)) == (std::vector<int>{ 1 }));  // unless the prompt is one
	CHECK(prompt_step_lengths(RequestSteps(3, 2, 1)) == (std::vector<int>{ 3 }));
	std::vector<int> lengths(10, 64);
	lengths.push_back(60);
	CHECK(prompt_step_lengths(RequestSteps(700, 64, 1)) == lengths);

	// the 513th token is an ubatch of its own
	CHECK(prompt_step_lengths(RequestSteps(513, 600, 1)) == (std::vector<int>{ 512, 1 }));
	lengths.assign(8, 64);
	lengths.push_back(1);
	CHECK(prompt_step_lengths(RequestSteps(513, 64, 1)) == lengths);
}

// For every prompt and chunk length: the steps cover the prompt in order, none is longer than the chunk length (3 when
// it is 2), and a step has a single token only if its ubatch does.
TEST(request_steps_cover_every_prompt_in_order)
{
	for (int chunk_length : { 2, 3, 8, 64 })
		for (int prompt = 1; prompt <= 1100; prompt++) {
			const RequestSteps steps(prompt, chunk_length, 1);
			int position = 0;
			for (int step = 0; step < steps.prompt_step_count(); step++) {
				CHECK(steps.first_position(step) == position);
				CHECK(steps.token_count(step) >= 1 &&
					steps.token_count(step) <= std::max(chunk_length, 3));
				CHECK(steps.token_count(step) > 1 || (position % 512 == 0 && prompt - position == 1));
				CHECK(position / 512 ==
					(position + steps.token_count(step) - 1) / 512);  // within one ubatch
				position += steps.token_count(step);
			}
			CHECK(position == prompt);
		}
}

// Every generated token but the last is one step, after the prompt's. Also the KV cache positions filled after each
// step.
TEST(request_steps_give_each_generated_token_a_step)
{
	const RequestSteps steps(513, 64, 5);
	CHECK(steps.prompt_step_count() == 9 && steps.step_count() == 9 + 5 - 1);
	CHECK(steps.token_count(7) == 64 && steps.token_count(8) == 1 && steps.token_count(9) == 1);
	CHECK(steps.first_position(8) == 512 && steps.first_position(9) == 513 && steps.first_position(12) == 516);
	CHECK(!steps.yields_token(7) && steps.yields_token(8) && steps.yields_token(9));
	CHECK(steps.end_position(7) == 512 && steps.end_position(8) == 513 && steps.end_position(12) == 517);
}

// A request fits if the KV cache has positions for its prompt and every generated token but the last.
TEST(request_steps_a_request_must_fit_the_kv_cache)
{
	CHECK(request_fits(7, 8, 32, 38) && !request_fits(7, 8, 32, 37));
	CHECK(!request_fits(0, 8, 32, 64));  // no prompt
	CHECK(!request_fits(7, 0, 32, 64));  // no chunk
	CHECK(!request_fits(7, 8, 0, 64));   // no token
	CHECK(request_fits(1, 1, 1, 1));
}
