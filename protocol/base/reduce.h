// The arithmetic of an all-reduce. The runtime, the protocol and the simulator's model all go by it, so that a sum has
// the same bits wherever it is produced.
//
// A partial sum is the shard's own bytes, then the added bytes. The sum is every shard's own bytes in rank order,
// unchanged, then the added bytes, summed word by word in rank order. A word has 4 bytes: a float, except in the
// simulator's model, which combines the words its own way. In slices, slice s of the sum is the sum of slice s of every
// partial sum.
//
// The head's all-reduce is an argmax: a partial sum is one or more (token, logit) entries, and the sum is the best
// entry of all.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <string>
#include <vector>

namespace protocol {

// Consecutive bytes of a value.
struct ByteRange {
	size_t offset, size;
	bool operator==(const ByteRange &) const = default;
};

// Slice `rank` of P of `bytes` added bytes, cut between words.
inline ByteRange slice_range(size_t bytes, int rank, int P)
{
	const size_t words = bytes / 4;
	const size_t begin = words * static_cast<size_t>(rank) / static_cast<size_t>(P);
	const size_t end = words * static_cast<size_t>(rank + 1) / static_cast<size_t>(P);
	return ByteRange{ .offset = 4 * begin, .size = 4 * (end - begin) };
}

// Sums `count` floats of each partial sum. Float addition is not associative: the rank order gives every node the same
// bits.
inline void add_floats(float *out, const std::vector<const float *> &partial_sums, size_t count)
{
	for (size_t i = 0; i < count; i++)
		out[i] = partial_sums[0][i];
	for (size_t rank = 1; rank < partial_sums.size(); rank++)
		for (size_t i = 0; i < count; i++)
			out[i] += partial_sums[rank][i];
}

inline std::string size_mismatch(size_t bytes, size_t added)
{
	return "a partial sum of " + std::to_string(bytes) + " bytes, of which " + std::to_string(added) + " to add";
}
// The sum of partial sums given in rank order, each its own bytes followed by `added` bytes. add(out, in, added)
// combines the added bytes; `in` points to those of each partial sum. Returns empty if there are no partial sums, and
// what is wrong if one is shorter than `added`.
template <class Add> std::expected<std::vector<char>, std::string> sum_partial_sums_with(
	const std::vector<std::vector<char>> &partial_sums, size_t added, Add &&add)
{
	if (partial_sums.empty())
		return std::vector<char>{};
	for (const auto &partial_sum : partial_sums)
		if (partial_sum.size() < added)
			return std::unexpected(size_mismatch(partial_sum.size(), added));
	std::vector<char> sum;
	std::vector<const char *> to_add;
	for (const auto &partial_sum : partial_sums) {
		sum.insert(sum.end(), partial_sum.begin(), partial_sum.end() - static_cast<std::ptrdiff_t>(added));
		to_add.push_back(partial_sum.data() + partial_sum.size() - added);
	}
	const size_t own = sum.size();
	sum.resize(own + added);
	add(sum.data() + own, to_add, added);
	return sum;
}

// The same for floats. Also returns what is wrong if `added` is not a multiple of 4.
inline std::expected<std::vector<char>, std::string> sum_partial_sums(
	const std::vector<std::vector<char>> &partial_sums, size_t added)
{
	if (!partial_sums.empty() && added % sizeof(float))
		return std::unexpected(size_mismatch(partial_sums[0].size(), added));
	return sum_partial_sums_with(
		partial_sums, added, [](char *out, const std::vector<const char *> &in, size_t byte_count) {
		std::vector<const float *> floats;
		for (const char *bytes : in)
			floats.push_back(reinterpret_cast<const float *>(bytes));
		add_floats(reinterpret_cast<float *>(out), floats, byte_count / sizeof(float));
	});
}

// An entry of the head's all-reduce.
struct LocalArgmax {
	int32_t token;
	float logit;
};
// Of equal logits the lower token wins, so that every node picks the same one.
inline bool is_better(const LocalArgmax &a, const LocalArgmax &b)
{
	return a.logit > b.logit || (a.logit == b.logit && a.token < b.token);
}
// An encoded entry is the token, then the logit.
inline constexpr size_t local_argmax_bytes = 8;
inline std::vector<char> encode_argmax(const LocalArgmax &entry)
{
	std::vector<char> bytes(local_argmax_bytes);
	memcpy(bytes.data(), &entry.token, 4);
	memcpy(bytes.data() + 4, &entry.logit, 4);
	return bytes;
}
inline LocalArgmax decode_argmax(const char *bytes)
{
	LocalArgmax entry;
	memcpy(&entry.token, bytes, 4);
	memcpy(&entry.logit, bytes + 4, 4);
	return entry;
}

// The best entry of the head's partial sums, encoded. Returns empty if there are no partial sums, and what is wrong if
// one is empty or not a whole number of entries.
inline std::expected<std::vector<char>, std::string> best_argmax(const std::vector<std::vector<char>> &partial_sums)
{
	if (partial_sums.empty())
		return std::vector<char>{};
	for (const auto &partial_sum : partial_sums)
		if (partial_sum.empty() || partial_sum.size() % local_argmax_bytes)
			return std::unexpected(
				"a partial sum of " + std::to_string(partial_sum.size()) + " bytes, not of bests of 8");
	const char *best = partial_sums[0].data();
	for (const auto &partial_sum : partial_sums)
		for (size_t offset = 0; offset < partial_sum.size(); offset += local_argmax_bytes)
			if (is_better(decode_argmax(partial_sum.data() + offset), decode_argmax(best)))
				best = partial_sum.data() + offset;
	return std::vector<char>(best, best + local_argmax_bytes);
}

// Joins a sum from its P slices, given in rank order. Each is the `own` own bytes of the shard of its rank, then its
// part of the summed bytes.
inline std::vector<char> join_slices(const std::vector<const std::vector<char> *> &slices, size_t own)
{
	size_t size = 0;
	for (const std::vector<char> *slice : slices)
		size += slice->size();
	std::vector<char> whole;
	whole.reserve(size);
	for (const std::vector<char> *slice : slices)
		whole.insert(whole.end(), slice->begin(), slice->begin() + static_cast<std::ptrdiff_t>(own));
	for (const std::vector<char> *slice : slices)
		whole.insert(whole.end(), slice->begin() + static_cast<std::ptrdiff_t>(own), slice->end());
	return whole;
}

}  // namespace protocol
