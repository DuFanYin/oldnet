// The simulation's made-up model: everything a step gives is a hash of what went in, so that any node
// computing a shard's step gives the same bits, a state that missed anything gives other bits, and
// the tokens do not depend on timing. Used by the nodes' compute side (fake_compute.cpp) and by the
// reference that computes a whole request in one place (invariants.cpp).
//
// A shard's state of a request is a hash, at first of the shard. A step's input (its position,
// its tokens, what the stage before handed on) is the same on every shard of a stage. At each all-reduce a
// shard's partial sum is a hash of its state and of the step so far; the sum is a hash of the partial sums in rank
// order (a value of a partial sum's size that says it). What the stage hands on is a hash of the step at its end, the same on every shard; a shard's
// state takes the step in. In the last stage a step whose head runs has one more all-reduce: a shard's partial sum
// is the best token of its rows and its logit, and the best of the partial sums is the step's token.
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>

inline uint64_t mix64(uint64_t a, uint64_t b)
{
	uint64_t z = a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2));
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
	return z ^ (z >> 31);
}

namespace model {

// Of a value's bytes: their number, and words sampled over the whole of them (the first 64 bytes, a
// word every 256 after, the last), so that a value cut short, run on or changed anywhere in its
// length gives another digest. word(i): the 8 bytes at offset i.
template <class Word> inline uint64_t digest_words(size_t n, Word word)
{
	uint64_t h = 0x84222325cbf29ce4ULL ^ n;
	size_t last = SIZE_MAX;
	for (size_t i = 0; i + 8 <= n; i += i < 64 ? 8 : 256)
		h = mix64(h, word(last = i));
	if (n >= 8 && last != n - 8)
		h = mix64(h, word(n - 8));
	return h;
}
inline uint64_t digest(const char *p, size_t n)
{
	return digest_words(n, [p](size_t i) {
		uint64_t x;
		memcpy(&x, p + i, 8);
		return x;
	});
}
inline uint64_t digest(const std::vector<char> &d) { return digest(d.data(), d.size()); }

// a value of n bytes that says h: h, then zeros
inline std::vector<char> bytes(uint64_t h, size_t n)
{
	std::vector<char> d(n < 8 ? 8 : n, 0);
	memcpy(d.data(), &h, 8);
	return d;
}
// the digest of bytes(h, n), without making them
inline uint64_t digest_of_bytes(uint64_t h, size_t n)
{
	return digest_words(n < 8 ? 8 : n, [h](size_t i) { return i == 0 ? h : 0; });
}

inline uint64_t state0(int shard, uint32_t req_id) { return mix64(mix64(0x5ea7, (uint64_t)shard), req_id); }

// the step's input: hidden_digest is 0 for stage 0
inline uint64_t input(int32_t pos, const std::vector<int32_t> &tokens, uint64_t hidden_digest)
{
	uint64_t d = mix64(0x1297, (uint64_t)pos);
	for (int32_t t : tokens)
		d = mix64(d, (uint64_t)(uint32_t)t);
	return mix64(d, hidden_digest);
}
inline uint64_t partial(uint64_t state, uint64_t acc, int allreduce) { return mix64(mix64(state, acc), (uint64_t)allreduce); }
inline uint64_t hidden(uint64_t acc) { return mix64(acc, 0x41dd); }
inline uint64_t next_state(uint64_t state, uint64_t acc) { return mix64(state, acc); }

struct Best {
	int32_t token;
	float logit;
};
// the best token of the rows of the head a shard of that rank has
inline Best head(uint64_t acc, int rank, int P, int vocab)
{
	const uint64_t h = mix64(mix64(acc, 0x7031), (uint64_t)rank);
	const int chunk = vocab / (P < 1 ? 1 : P);
	return Best{ (int32_t)(h % (uint64_t)chunk) + rank * chunk, (float)((h >> 40) & 0xffff) / 65536.0f };
}

}	// namespace model
