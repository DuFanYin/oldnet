// Tests of a request's steps (protocol/base/request_steps.h).
#include <algorithm>
#include <vector>

#include "protocol/base/request_steps.h"
#include "tests/check.h"

using namespace protocol;

static std::vector<int> lengths(const RequestSteps &d)
{
	std::vector<int> v;
	for (int i = 0; i < d.M(); i++)
		v.push_back(d.T(i));
	return v;
}

TEST(request_steps)
{
	CHECK(lengths(RequestSteps(20, 64, 1)) == (std::vector<int>{ 20 }));
	CHECK(lengths(RequestSteps(64, 64, 1)) == (std::vector<int>{ 64 }));
	CHECK(lengths(RequestSteps(65, 64, 1)) == (std::vector<int>{ 63, 2 }));	// never one token alone
	CHECK(lengths(RequestSteps(129, 64, 1)) == (std::vector<int>{ 64, 63, 2 }));
	CHECK(lengths(RequestSteps(1, 64, 1)) == (std::vector<int>{ 1 }));		// unless the prompt is one
	CHECK(lengths(RequestSteps(3, 2, 1)) == (std::vector<int>{ 3 }));
	// ubatches of 512 first, as one node would cut it: the 513th token is a ubatch of its own
	const RequestSteps d(513, 64, 5);
	CHECK(d.M() == 9 && d.T(7) == 64 && d.T(8) == 1 && d.pos(8) == 512);
	// the generated tokens: one step each, after the prompt's
	CHECK(d.T(9) == 1 && d.pos(9) == 513 && d.pos(12) == 516);
	CHECK(!d.final(7) && d.final(8) && d.final(9));
	// every step, the prompt's and those of the tokens it generates but the last; the KV cache's positions after each;
	// a request fits a KV cache of its prompt and the tokens it generates but the last
	CHECK(d.L() == 9 + 5 - 1 && d.end(7) == 512 && d.end(8) == 513 && d.end(12) == 517);
	CHECK(fits(7, 8, 32, 38) && !fits(7, 8, 32, 37));
	CHECK(!fits(0, 8, 32, 64) && !fits(7, 0, 32, 64) && !fits(7, 8, 0, 64) && fits(1, 1, 1, 1));	// no prompt, no chunk, no token
	// every prompt, every chunk length: the steps cover the prompt in order, none is longer than
	// the chunk length (3 when it is 2), and a token is alone only where a piece of 512 leaves it
	for (int L : { 2, 3, 8, 64 })
		for (int m = 1; m <= 1100; m++) {
			const RequestSteps v(m, L, 1);
			int at = 0;
			for (int i = 0; i < v.M(); i++) {
				CHECK(v.pos(i) == at && v.T(i) >= 1 && v.T(i) <= std::max(L, 3));
				CHECK(v.T(i) > 1 || (at % 512 == 0 && m - at == 1));
				CHECK(at / 512 == (at + v.T(i) - 1) / 512);	// within one piece
				at += v.T(i);
			}
			CHECK(at == m);
		}
	// the steps are a function of the prompt's length and the chunk length alone: a node that
	// replays its log repeats them. Pinned, so that a change of them is seen: pieces of 512 tokens, as
	// the reference computes them, each cut in chunks; a chunk of one token only where the
	// pieces leave one (the KV cache depends on which tokens are computed alone)
	auto lengths = [](const RequestSteps &d) {
		std::vector<int> v;
		for (int i = 0; i < d.M(); i++)
			v.push_back(d.T(i));
		return v;
	};
	std::vector<int> want(10, 64);
	want.push_back(60);
	CHECK(lengths(RequestSteps(700, 64, 1)) == want);
	CHECK(lengths(RequestSteps(129, 64, 1)) == (std::vector<int>{ 64, 63, 2 }));
	CHECK(lengths(RequestSteps(513, 600, 1)) == (std::vector<int>{ 512, 1 }));
	want.assign(8, 64);
	want.push_back(1);
	CHECK(lengths(RequestSteps(513, 64, 1)) == want);
}
