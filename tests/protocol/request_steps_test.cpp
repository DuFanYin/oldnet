// Tests of a request's steps (protocol/request_steps.h).
#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

static std::vector<int> lengths(const RequestSteps &d)
{
	std::vector<int> v;
	for (int i = 0; i < d.M(); i++)
		v.push_back(d.T(i));
	return v;
}

void test_request_steps()
{
	CHECK(lengths(RequestSteps(20, 64)) == (std::vector<int>{ 20 }));
	CHECK(lengths(RequestSteps(64, 64)) == (std::vector<int>{ 64 }));
	CHECK(lengths(RequestSteps(65, 64)) == (std::vector<int>{ 63, 2 }));	// never one token alone
	CHECK(lengths(RequestSteps(129, 64)) == (std::vector<int>{ 64, 63, 2 }));
	CHECK(lengths(RequestSteps(1, 64)) == (std::vector<int>{ 1 }));		// unless the prompt is one
	CHECK(lengths(RequestSteps(3, 2)) == (std::vector<int>{ 3 }));
	// ubatches of 512 first, as one node would cut it: the 513th token is a ubatch of its own
	const RequestSteps d(513, 64);
	CHECK(d.M() == 9 && d.T(7) == 64 && d.T(8) == 1 && d.pos(8) == 512);
	// the generated tokens: one step each, after the prompt's
	CHECK(d.T(9) == 1 && d.pos(9) == 513 && d.pos(12) == 516);
	CHECK(!d.final(7) && d.final(8) && d.final(9));
	// every prompt, every chunk length: the steps cover the prompt in order, none is longer than
	// the chunk length (3 when it is 2), and a token is alone only where a piece of 512 leaves it
	for (int L : { 2, 3, 8, 64 })
		for (int m = 1; m <= 1100; m++) {
			const RequestSteps v(m, L);
			int at = 0;
			for (int i = 0; i < v.M(); i++) {
				CHECK(v.pos(i) == at && v.T(i) >= 1 && v.T(i) <= std::max(L, 3));
				CHECK(v.T(i) > 1 || (at % 512 == 0 && m - at == 1));
				CHECK(at / 512 == (at + v.T(i) - 1) / 512);	// within one piece
				at += v.T(i);
			}
			CHECK(at == m);
		}
	// the steps are a function of the prompt's length and the chunk length alone: a recomputation
	// repeats them. Pinned, so that a change of them is seen: pieces of 512 tokens, as
	// the reference computes them, each cut in chunks; a chunk of one token only where the
	// pieces leave one (the state depends on which tokens are computed alone)
	auto lengths = [](const RequestSteps &d) {
		std::vector<int> v;
		for (int i = 0; i < d.M(); i++)
			v.push_back(d.T(i));
		return v;
	};
	std::vector<int> want(10, 64);
	want.push_back(60);
	CHECK(lengths(RequestSteps(700, 64)) == want);
	CHECK(lengths(RequestSteps(129, 64)) == (std::vector<int>{ 64, 63, 2 }));
	CHECK(lengths(RequestSteps(513, 600)) == (std::vector<int>{ 512, 1 }));
	want.assign(8, 64);
	want.push_back(1);
	CHECK(lengths(RequestSteps(513, 64)) == want);
}
