// Tests of an all-reduce's arithmetic (protocol/base/reduce.h).
#include <cstring>
#include <string>
#include <vector>

#include "protocol/base/reduce.h"
#include "tests/check.h"

using namespace protocol;

namespace {

std::vector<char> floats(std::initializer_list<float> v)
{
	std::vector<char> b(v.size() * sizeof(float));
	memcpy(b.data(), v.begin(), b.size());
	return b;
}

float word(const std::vector<char> &b, size_t i)
{
	float f;
	memcpy(&f, b.data() + i * sizeof(float), sizeof(f));
	return f;
}

}	// namespace

// an all-reduce's arithmetic (protocol/base/reduce.h)
TEST(reduce)
{
	std::string why;
	// in rank order, each added to the sum so far: 1 + 1e8 rounds to 1e8, so the first word is 0; the
	// other way round, 1
	const std::vector<std::vector<char>> p = { floats({ 1, 2 }), floats({ 1e8f, 3 }), floats({ -1e8f, 4 }) };
	std::vector<char> s = reduce_floats(p, 8, why);
	CHECK(why.empty() && s.size() == 8 && word(s, 0) == 0 && word(s, 1) == 9);
	s = reduce_floats({ p[2], p[1], p[0] }, 8, why);
	CHECK(word(s, 0) == 1 && word(s, 1) == 9);
	// each node's own first, as it is, in rank order, then the rest added: a share and a logit each; shares alone
	s = reduce_floats({ floats({ 5, 1 }), floats({ 6, 2 }), floats({ 7, 3 }) }, 4, why);
	CHECK(s == floats({ 5, 6, 7, 6 }));
	CHECK(reduce_floats({ floats({ 5, 1 }), floats({ 6, 2 }) }, 0, why) == floats({ 5, 1, 6, 2 }));
	// a slice: its own rank's with that node's own before it
	CHECK(reduce_floats({ floats({ 1 }), floats({ 9, 2 }), floats({ 3 }) }, 4, why) == floats({ 9, 6 }));
	CHECK(why.empty());
	// in slices: slice s of what is added (whole words, as even as they go), and the P slices of the sum, each its own
	// rank's own bytes and then that slice of the partial sums added, joined, are the sum
	CHECK(slice_of(40, 0, 3).at == 0 && slice_of(40, 0, 3).size == 12 && slice_of(40, 1, 3).at == 12 && slice_of(40, 2, 3).at == 24 &&
	      slice_of(40, 2, 3).size == 16 && slice_of(6, 0, 2).size == 0 && slice_of(6, 1, 2).at == 0 && slice_of(6, 1, 2).size == 4);
	{
		std::vector<std::vector<char>> parts;
		for (int k = 0; k < 3; k++) {
			std::vector<float> f = { 100.0f + (float)k };	// its own
			for (int i = 0; i < 10; i++)
				f.push_back(i * 0.37f + k * 1e7f - (k == 2 ? 2e7f : 0));
			parts.emplace_back((const char *)f.data(), (const char *)(f.data() + f.size()));
		}
		const std::vector<char> whole = reduce_floats(parts, 40, why);
		std::vector<std::vector<char>> sums;
		for (int sl = 0; sl < 3; sl++) {
			const ByteRange r = slice_of(40, sl, 3);
			std::vector<std::vector<char>> slices;
			for (int k = 0; k < 3; k++) {
				std::vector<char> d;
				if (k == sl)
					d.assign(parts[k].begin(), parts[k].begin() + 4);
				d.insert(d.end(), parts[k].begin() + 4 + (long)r.at, parts[k].begin() + 4 + (long)(r.at + r.size));
				slices.push_back(std::move(d));
			}
			sums.push_back(reduce_floats(slices, r.size, why));
		}
		CHECK(whole.size() == 3 * 4 + 40 && join_slices({ &sums[0], &sums[1], &sums[2] }, 4) == whole && why.empty());
	}
	// the head's: the highest logit, the lowest token of equals, whatever their order; a partner's partial sum is its
	// rows' best and then its stages' shards', one after another
	auto argmax = [](int32_t token, float logit) { return argmax_bytes(LocalArgmax{ token, logit }); };
	s = argmax_of({ argmax(7, 1), argmax(8, 3), argmax(9, 3) }, why);
	CHECK(s == argmax(8, 3));
	CHECK(argmax_of({ argmax(9, 3), argmax(8, 3), argmax(7, 1) }, why) == argmax(8, 3));
	auto cat = [](std::vector<std::vector<char>> bs) {
		std::vector<char> o;
		for (const auto &b : bs)
			o.insert(o.end(), b.begin(), b.end());
		return o;
	};
	const std::vector<char> partner = cat({ argmax(50, 2), argmax(3, 4), argmax(9, 4) });
	CHECK(argmax_of({ partner, argmax(60, 1) }, why) == argmax(3, 4));
	CHECK(argmax_of({ argmax(60, 1), partner, argmax(2, 4) }, why) == argmax(2, 4) && why.empty());
	// fewer bytes than are added, what is added not of floats, the head's not of bests of 8 bytes: none, and why
	CHECK(reduce_floats({ floats({ 1 }), floats({ 1, 2 }) }, 8, why).empty() && !why.empty());
	why.clear();
	CHECK(reduce_floats({ floats({ 1, 2 }), floats({ 1, 2 }) }, 6, why).empty() && !why.empty());
	why.clear();
	CHECK(argmax_of({ floats({ 1, 2, 3 }), floats({ 1, 2, 3 }) }, why).empty() && !why.empty());
	why.clear();
	CHECK(reduce_floats({}, 0, why).empty() && argmax_of({}, why).empty() && why.empty());
}
