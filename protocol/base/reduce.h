// All-reduce arithmetic. The compute side (model/, runtime/), the protocol and the simulator's model all go by it.
//
// A partial sum is the shard's own bytes followed by the added bytes. The sum has every shard's own bytes in rank
// order, unchanged, then the added bytes, summed word by word in rank order. A word has 4 bytes: a float on the compute
// side; the simulator's model combines the words its own way. The added bytes may travel in P slices: slice s of the
// sum is the sum of slice s of every partial sum.
//
// The head's all-reduce is an argmax instead. A partial sum is one or more (token, logit) entries, and the sum is the
// best of all entries.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace protocol {

struct ByteRange {
	size_t offset, size;
};

// Slice `rank` of P of `bytes` added bytes. Slices are cut between words.
inline ByteRange slice_range(size_t bytes, int rank, int P)
{
	const size_t words = bytes / 4;
	const size_t begin = words * (size_t)rank / (size_t)P;
	const size_t end = words * (size_t)(rank + 1) / (size_t)P;
	return ByteRange{ .offset = 4 * begin, .size = 4 * (end - begin) };
}

// Sums `count` floats of each partial sum, in rank order. Float addition is not associative: every node and the
// reference must use this order to get the same bits.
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
// combines the added bytes; `in` points to those of each partial sum. Returns empty if there are no partial sums.
// Returns empty and sets `why` if one is shorter than `added`.
template <class Add> std::vector<char> sum_partial_sums_with(
	const std::vector<std::vector<char>> &partial_sums, size_t added, Add &&add, std::string &why)
{
	if (partial_sums.empty())
		return {};
	for (const auto &partial_sum : partial_sums)
		if (partial_sum.size() < added) {
			why = size_mismatch(partial_sum.size(), added);
			return {};
		}
	std::vector<char> sum;
	std::vector<const char *> to_add;
	for (const auto &partial_sum : partial_sums) {
		sum.insert(sum.end(), partial_sum.begin(), partial_sum.end() - (long)added);
		to_add.push_back(partial_sum.data() + partial_sum.size() - added);
	}
	const size_t own = sum.size();
	sum.resize(own + added);
	add(sum.data() + own, to_add, added);
	return sum;
}

// The compute side's sum: sum_partial_sums_with for floats. Also returns empty and sets `why` if `added` is not a
// multiple of 4.
inline std::vector<char> sum_partial_sums(
	const std::vector<std::vector<char>> &partial_sums, size_t added, std::string &why)
{
	if (!partial_sums.empty() && added % sizeof(float)) {
		why = size_mismatch(partial_sums[0].size(), added);
		return {};
	}
	return sum_partial_sums_with(
		partial_sums, added, [](char *out, const std::vector<const char *> &in, size_t byte_count) {
		std::vector<const float *> floats;
		for (const char *bytes : in)
			floats.push_back((const float *)bytes);
		add_floats((float *)out, floats, byte_count / sizeof(float));
	}, why);
}

// An entry of the head's all-reduce.
struct LocalArgmax {
	int32_t token;
	float logit;
};
// The higher logit wins; of equal logits, the lower token.
inline bool is_better(const LocalArgmax &a, const LocalArgmax &b)
{
	return a.logit > b.logit || (a.logit == b.logit && a.token < b.token);
}
// the token, then the logit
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

// The best entry of the head's partial sums, encoded. Returns empty if there are no partial sums. Returns empty and
// sets `why` if one is empty or not a whole number of entries.
inline std::vector<char> best_argmax(const std::vector<std::vector<char>> &partial_sums, std::string &why)
{
	if (partial_sums.empty())
		return {};
	for (const auto &partial_sum : partial_sums)
		if (partial_sum.empty() || partial_sum.size() % local_argmax_bytes) {
			why = "a partial sum of " + std::to_string(partial_sum.size()) + " bytes, not of bests of 8";
			return {};
		}
	const char *best = partial_sums[0].data();
	for (const auto &partial_sum : partial_sums)
		for (size_t offset = 0; offset < partial_sum.size(); offset += local_argmax_bytes)
			if (is_better(decode_argmax(partial_sum.data() + offset), decode_argmax(best)))
				best = partial_sum.data() + offset;
	return std::vector<char>(best, best + local_argmax_bytes);
}

// Joins a sum from its P slices, given in rank order. Each slice is the `own` own bytes of the shard of its rank, then
// its part of the summed bytes.
inline std::vector<char> join_slices(const std::vector<const std::vector<char> *> &slices, size_t own)
{
	size_t size = 0;
	for (const std::vector<char> *slice : slices)
		size += slice->size();
	std::vector<char> whole;
	whole.reserve(size);
	for (const std::vector<char> *slice : slices)
		whole.insert(whole.end(), slice->begin(), slice->begin() + (long)own);
	for (const std::vector<char> *slice : slices)
		whole.insert(whole.end(), slice->begin() + (long)own, slice->end());
	return whole;
}

}  // namespace protocol
