// Tests of all-reduce arithmetic (protocol/base/reduce.h).
#include <cstring>
#include <string>
#include <vector>

#include "protocol/base/reduce.h"
#include "tests/check.h"

using namespace protocol;

namespace {

using Bytes = std::vector<char>;

Bytes floats(const std::vector<float> &values)
{
	Bytes bytes(values.size() * sizeof(float));
	memcpy(bytes.data(), values.data(), bytes.size());
	return bytes;
}

float float_at(const Bytes &bytes, size_t i)
{
	float value;
	memcpy(&value, bytes.data() + i * sizeof(float), sizeof(value));
	return value;
}

Bytes concatenated(const std::vector<Bytes> &pieces)
{
	Bytes all;
	for (const Bytes &piece : pieces)
		all.insert(all.end(), piece.begin(), piece.end());
	return all;
}

Bytes argmax(int32_t token, float logit) { return encode_argmax(LocalArgmax{ token, logit }); }

}  // namespace

// 1 + 1e8 rounds to 1e8, so in rank order the first word is 0, and in the reverse order it is 1.
TEST(reduce_adds_in_rank_order)
{
	const Bytes partial_sum_0 = floats({ 1, 2 });
	const Bytes partial_sum_1 = floats({ 1e8f, 3 });
	const Bytes partial_sum_2 = floats({ -1e8f, 4 });
	const Bytes in_order = sum_partial_sums({ partial_sum_0, partial_sum_1, partial_sum_2 }, 8).value();
	CHECK(in_order.size() == 8 && float_at(in_order, 0) == 0 && float_at(in_order, 1) == 9);
	const Bytes reversed = sum_partial_sums({ partial_sum_2, partial_sum_1, partial_sum_0 }, 8).value();
	CHECK(float_at(reversed, 0) == 1 && float_at(reversed, 1) == 9);
}

TEST(reduce_keeps_each_shards_own_bytes)
{
	CHECK(sum_partial_sums({ floats({ 5, 1 }), floats({ 6, 2 }), floats({ 7, 3 }) }, 4) == floats({ 5, 6, 7, 6 }));
	CHECK(sum_partial_sums({ floats({ 5, 1 }), floats({ 6, 2 }) }, 0) == floats({ 5, 1, 6, 2 }));  // nothing added
	// a slice: only the shard of the slice's rank puts its own bytes first
	CHECK(sum_partial_sums({ floats({ 1 }), floats({ 9, 2 }), floats({ 3 }) }, 4) == floats({ 9, 6 }));
}

// 40 bytes are 10 words: slices of 3, 3 and 4. Of 6 bytes only one word is whole.
TEST(reduce_slices_are_whole_words)
{
	CHECK(slice_range(40, 0, 3).offset == 0 && slice_range(40, 0, 3).size == 12);
	CHECK(slice_range(40, 1, 3).offset == 12);
	CHECK(slice_range(40, 2, 3).offset == 24 && slice_range(40, 2, 3).size == 16);
	CHECK(slice_range(6, 0, 2).size == 0);
	CHECK(slice_range(6, 1, 2).offset == 0 && slice_range(6, 1, 2).size == 4);
}

TEST(reduce_slices_joined_are_the_sum)
{
	const size_t own = 4, added = 40;
	std::vector<Bytes> partial_sums;
	for (int rank = 0; rank < 3; rank++) {
		std::vector<float> values = { 100.0f + static_cast<float>(rank) };  // its own bytes
		for (int i = 0; i < 10; i++)
			values.push_back(static_cast<float>(i) * 0.37f + static_cast<float>(rank) * 1e7f -
				(rank == 2 ? 2e7f : 0));
		partial_sums.push_back(floats(values));
	}
	const Bytes whole = sum_partial_sums(partial_sums, added).value();
	std::vector<Bytes> sums;
	for (int slice = 0; slice < 3; slice++) {
		const ByteRange range = slice_range(added, slice, 3);
		std::vector<Bytes> slices;
		for (int rank = 0; rank < 3; rank++) {
			const auto begin = partial_sums[static_cast<size_t>(rank)].begin();
			const auto cut = begin + static_cast<long>(own + range.offset);
			const Bytes own_bytes = rank == slice ? Bytes(begin, begin + static_cast<long>(own)) : Bytes{};
			slices.push_back(concatenated({ own_bytes, Bytes(cut, cut + static_cast<long>(range.size)) }));
		}
		sums.push_back(sum_partial_sums(slices, range.size).value());
	}
	CHECK(whole.size() == 3 * own + added);
	CHECK(join_slices({ &sums[0], &sums[1], &sums[2] }, own) == whole);
}

// Of equal logits the lowest token wins, in whatever order they come. A gathering shard's partial sum has several
// entries: its own, then those of the shards it gathers for.
TEST(reduce_takes_the_best_entry_of_the_head)
{
	CHECK(best_argmax({ argmax(7, 1), argmax(8, 3), argmax(9, 3) }) == argmax(8, 3));
	CHECK(best_argmax({ argmax(9, 3), argmax(8, 3), argmax(7, 1) }) == argmax(8, 3));
	const Bytes gatherer = concatenated({ argmax(50, 2), argmax(3, 4), argmax(9, 4) });
	CHECK(best_argmax({ gatherer, argmax(60, 1) }) == argmax(3, 4));
	CHECK(best_argmax({ argmax(60, 1), gatherer, argmax(2, 4) }) == argmax(2, 4));
}

// Malformed partial sums say why. No partial sums at all is not an error.
TEST(reduce_says_why_it_gives_none)
{
	const std::vector<Bytes> none;
	CHECK(!sum_partial_sums({ floats({ 1 }), floats({ 1, 2 }) }, 8).error_or("").empty());
	CHECK(!sum_partial_sums({ floats({ 1, 2 }), floats({ 1, 2 }) }, 6).error_or("").empty());
	CHECK(!best_argmax({ floats({ 1, 2, 3 }), floats({ 1, 2, 3 }) }).error_or("").empty());
	CHECK(sum_partial_sums(none, 0) == Bytes{} && best_argmax(none) == Bytes{});
}
