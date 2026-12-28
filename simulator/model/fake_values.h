// The values of the made-up model. Each value is a hash of what went into it. So every node that computes a step of a
// shard gives the same bits, a KV cache that missed anything gives other bits, and the tokens do not depend on timing.
// The nodes' compute side (node/compute.cpp) and the reference (reference.cpp) both use these functions.
// A partial sum carries its hash in its own bytes and again in each of the P slices of the rest
// (protocol/base/reduce.h, slice_range). So the sum has the same bits whether it is added whole or slice by slice. A
// step's token is the best of the best head rows of all shards.
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>

#include "protocol/base/reduce.h"
#include "simulator/base/rng.h"

namespace simulator {

// A digest of a value of `size` bytes: its length, the words of its first 64 bytes, one word every 256 bytes after
// that, and its last word. It changes if the value is cut short, extended, or changed in one of these words.
// word(offset): the 8 bytes at that offset.
template <class Word> inline uint64_t digest_words(size_t size, Word word)
{
	uint64_t hash = 0x84222325cbf29ce4ULL ^ size;
	size_t last = SIZE_MAX;
	for (size_t offset = 0; offset + 8 <= size; offset += offset < 64 ? 8 : 256)
		hash = mix64(hash, word(last = offset));
	if (size >= 8 && last != size - 8)
		hash = mix64(hash, word(size - 8));
	return hash;
}
inline uint64_t digest(const char *bytes, size_t size)
{
	return digest_words(size, [bytes](size_t offset) {
		uint64_t word;
		memcpy(&word, bytes + offset, 8);
		return word;
	});
}
inline uint64_t digest(const std::vector<char> &bytes) { return digest(bytes.data(), bytes.size()); }

// A value of `size` bytes, at least 8: the hash, then zeros.
inline std::vector<char> make_value(uint64_t hash, size_t size)
{
	std::vector<char> bytes(size < 8 ? 8 : size, 0);
	memcpy(bytes.data(), &hash, 8);
	return bytes;
}
// The 8 bytes at `offset` of a value that begins with the first `hash_bytes` bytes of the hash (at most 8) and is zero
// after them. With it digest_words() reads a value that was never produced. The last word it reads may begin inside the
// hash: it does in a value of 9 to 15 bytes.
inline uint64_t word_at(uint64_t hash, size_t hash_bytes, size_t offset)
{
	unsigned char bytes[16] = {};
	memcpy(bytes, &hash, hash_bytes < 8 ? hash_bytes : 8);
	uint64_t word = 0;
	if (offset < 8)
		memcpy(&word, bytes + offset, 8);
	return word;
}
// digest(make_value(hash, size)), without producing the value.
inline uint64_t digest_of_value(uint64_t hash, size_t size)
{
	return digest_words(size < 8 ? 8 : size, [hash](size_t offset) { return word_at(hash, 8, offset); });
}

inline uint64_t empty_kv_cache_hash(int shard, uint32_t request)
{
	return mix64(mix64(0x5ea7, (uint64_t)shard), request);
}

// The hash of a step's input. hidden_digest is 0 at stage 0.
inline uint64_t step_input_hash(int32_t first_position, const std::vector<int32_t> &tokens, uint64_t hidden_digest)
{
	uint64_t hash = mix64(0x1297, (uint64_t)first_position);
	for (int32_t token : tokens)
		hash = mix64(hash, (uint64_t)(uint32_t)token);
	return mix64(hash, hidden_digest);
}
inline uint64_t partial_sum_hash(uint64_t kv_cache, uint64_t running_hash, int allreduce)
{
	return mix64(mix64(kv_cache, running_hash), (uint64_t)allreduce);
}

// What a value of `size` bytes can hold of a hash: its first `size` bytes, at most 8, then zeros.
inline uint64_t truncated_hash(uint64_t hash, size_t size)
{
	uint64_t leading = 0;
	memcpy(&leading, &hash, size < 8 ? size : 8);
	return leading;
}
inline void write_hash(std::vector<char> &bytes, size_t offset, size_t size, uint64_t hash)
{
	memcpy(bytes.data() + offset, &hash, size < 8 ? size : 8);
}
// Mixed into the hash that the own bytes of a partial sum carry.
constexpr uint64_t own_salt = 0x6f776e;
// A partial sum of `size` bytes, the first `own` of which are its own. The own bytes carry the hash mixed with
// own_salt. Each of the P slices of the rest carries the hash mixed with the slice's number. All other bytes are zero.
inline std::vector<char> make_partial_sum(uint64_t hash, size_t size, size_t own, int P)
{
	std::vector<char> bytes(size < 8 ? 8 : size, 0);
	if (own)
		write_hash(bytes, 0, own, mix64(hash, own_salt));
	for (int slice = 0; slice < P; slice++) {
		const protocol::ByteRange slice_range = protocol::slice_range(size - own, slice, P);
		write_hash(bytes, own + slice_range.offset, slice_range.size, mix64(hash, (uint64_t)slice));
	}
	return bytes;
}
// The digest of one slice of the added bytes of make_partial_sum(hash, ...), without producing them. added: how many
// added bytes the partial sum has in all.
inline uint64_t digest_of_slice(uint64_t hash, size_t added, int slice, int P)
{
	const protocol::ByteRange slice_range = protocol::slice_range(added, slice, P);
	const uint64_t slice_hash = mix64(hash, (uint64_t)slice);
	return digest_words(slice_range.size,
		[slice_hash, size = slice_range.size](size_t offset) { return word_at(slice_hash, size, offset); });
}
// The hash that a slice of the sum carries. slices: this slice (`size` bytes) of each partial sum, in rank order.
inline uint64_t hash_of_slice_sum(const std::vector<const char *> &slices, size_t size)
{
	uint64_t hash = 0;
	for (const char *slice : slices)
		hash = mix64(hash, digest(slice, size));
	return hash;
}
// Adds the bytes offset .. offset + size of the partial sums (the added bytes of each, in rank order) and puts the
// result at `offset` of `out`: a value that carries hash_of_slice_sum() of them. Done for each slice of the added
// bytes, this gives the whole sum (protocol/base/reduce.h, sum_partial_sums_with).
inline void sum_range(char *out, const std::vector<const char *> &partial_sums, size_t offset, size_t size)
{
	std::vector<const char *> slices;
	for (const char *partial_sum : partial_sums)
		slices.push_back(partial_sum + offset);
	const uint64_t hash = hash_of_slice_sum(slices, size);
	memcpy(out + offset, &hash, size < 8 ? size : 8);
}
inline void sum_by_slices(char *out, const std::vector<const char *> &partial_sums, size_t added, int P)
{
	for (int slice = 0; slice < P; slice++) {
		const protocol::ByteRange slice_range = protocol::slice_range(added, slice, P);
		sum_range(out, partial_sums, slice_range.offset, slice_range.size);
	}
}
// The digest of a sum: of what the own bytes of each of the P shards carry (`own` bytes each), then of what each of the
// P slices of the rest carries.
inline uint64_t digest_of_sum(const std::vector<char> &sum, size_t own, int P)
{
	uint64_t hash = 0;
	auto mix_leading_bytes = [&](size_t offset, size_t size) {
		uint64_t leading = 0;
		memcpy(&leading, sum.data() + offset, size < 8 ? size : 8);
		hash = mix64(hash, leading);
	};
	for (int rank = 0; rank < P && own; rank++)
		mix_leading_bytes((size_t)rank * own, own);
	const size_t rest = sum.size() - (size_t)P * own;
	for (int slice = 0; slice < P; slice++) {
		const protocol::ByteRange slice_range = protocol::slice_range(rest, slice, P);
		mix_leading_bytes((size_t)P * own + slice_range.offset, slice_range.size);
	}
	return hash;
}
inline uint64_t hidden_state_hash(uint64_t running_hash) { return mix64(running_hash, 0x41dd); }
inline uint64_t head_input_hash(uint64_t running_hash) { return mix64(running_hash, 0x4ead); }
inline uint64_t next_kv_cache_hash(uint64_t kv_cache, uint64_t running_hash) { return mix64(kv_cache, running_hash); }

// The best token among the head rows of one of S shards, for a head input with this digest.
inline protocol::LocalArgmax fake_argmax(uint64_t head_input_digest, int shard, int S, int vocab_size)
{
	const uint64_t hash = mix64(mix64(head_input_digest, 0x7031), (uint64_t)shard);
	const int rows_per_shard = vocab_size / (S < 1 ? 1 : S);
	return protocol::LocalArgmax{ (int32_t)(hash % (uint64_t)rows_per_shard) + shard * rows_per_shard,
		(float)((hash >> 40) & 0xffff) / 65536.0f };
}

}  // namespace simulator
