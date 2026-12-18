// The simulation's made-up model: everything a step gives is a hash of what went in, so that any node
// computing a shard's step gives the same bits, a state that missed anything gives other bits, and
// the tokens do not depend on timing. Used by the nodes' compute side (fake_compute.cpp) and by the
// reference that computes a whole request in one place (invariants.cpp).
//
// A shard's state of a request is a hash, at first of the shard. A step's input (its position,
// its tokens, what the stage before handed on) is the same on every shard of a stage. At each all-reduce a
// shard's partial sum is a hash of its state and of the step so far, said in its own bytes (WorldConfig::own_bytes: its
// share, which the sum takes as it is) and in each of the P slices of the rest (as the protocol cuts it:
// protocol/reduce.h, slice_of); the sum is the partial sums' own bytes in rank order, then slice by slice a hash of that
// slice of the partial sums in rank order (a value of a slice's size that says it): as a sum added word by word, the
// sum's slice is the sum of the slices, so the sum is the same bits whether added whole or slice by slice. The step
// takes in what each node's own bytes and each slice of the sum say.
// What the stage hands on is a hash of the step at its end, the same on every shard; a shard's
// state takes the step in. In the last stage a step whose head runs has one more all-reduce, of every shard: the last
// stage's input to the head is a hash of the step at its end, which it hands every other stage; a shard's best is the
// best token of its rows of the head on that input's bytes, and its logit; the best of them all (the highest logit,
// the lowest token of equals), whatever the partial sums they come in, is the step's token.
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>

#include "protocol/reduce.h"

namespace simulator {

inline uint64_t mix64(uint64_t a, uint64_t b)
{
	uint64_t z = a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2));
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
	return z ^ (z >> 31);
}

namespace fake_model {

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

// what n bytes that say h say: h, as much of it as they hold
inline uint64_t head_of(uint64_t h, size_t n)
{
	uint64_t x = 0;
	memcpy(&x, &h, n < 8 ? n : 8);
	return x;
}
inline void put(std::vector<char> &d, size_t at, size_t n, uint64_t h) { memcpy(d.data() + at, &h, n < 8 ? n : 8); }
// what a partial sum's own bytes say, of the partial sum's hash h
constexpr uint64_t OWN = 0x6f776e;
// a partial sum of n bytes, its first own bytes its own, that says h: in its own, h mixed with OWN; in each of the
// P slices of the rest, h mixed with the slice's number; each then zeros
inline std::vector<char> partial_value(uint64_t h, size_t n, size_t own, int P)
{
	std::vector<char> d(n < 8 ? 8 : n, 0);
	if (own)
		put(d, 0, own, mix64(h, OWN));
	for (int s = 0; s < P; s++) {
		const base::ByteRange sl = base::slice_of(n - own, s, P);
		put(d, own + sl.at, sl.size, mix64(h, (uint64_t)s));
	}
	return d;
}
// the digest of slice s of what is added of partial_value(h, ., ., P), n bytes, without making them
inline uint64_t digest_of_slice(uint64_t h, size_t n, int s, int P)
{
	const base::ByteRange sl = base::slice_of(n, s, P);
	return digest_words(sl.size, [h, s](size_t i) { return i == 0 ? mix64(h, (uint64_t)s) : 0; });
}
// what slice s of the sum says, of that slice (n bytes) of each partial sum in rank order
inline uint64_t slice_sum(const std::vector<const char *> &slices, size_t n)
{
	uint64_t h = 0;
	for (const char *p : slices)
		h = mix64(h, digest(p, n));
	return h;
}
// What is added of partial sums (in: each one's added bytes, in rank order), n bytes from `at` of each: a value of n
// bytes that says slice_sum of them, put at `at` of out. add_range of each slice of what is added (slice_of) is the
// sum's (protocol/reduce.h's reduce_with); add_range of a slice alone is that slice of the sum.
inline void add_range(char *out, const std::vector<const char *> &in, size_t at, size_t n)
{
	std::vector<const char *> ps;
	for (const char *p : in)
		ps.push_back(p + at);
	const uint64_t h = slice_sum(ps, n);
	memcpy(out + at, &h, n < 8 ? n : 8);
}
inline void add_sliced(char *out, const std::vector<const char *> &in, size_t n, int P)
{
	for (int s = 0; s < P; s++) {
		const base::ByteRange sl = base::slice_of(n, s, P);
		add_range(out, in, sl.at, sl.size);
	}
}
// what a sum says: what each of the P nodes' own bytes says (own each), then each of the P slices of the rest
inline uint64_t sum_said(const std::vector<char> &sum, size_t own, int P)
{
	uint64_t h = 0;
	auto said = [&](size_t at, size_t n) {
		uint64_t x = 0;
		memcpy(&x, sum.data() + at, n < 8 ? n : 8);
		h = mix64(h, x);
	};
	for (int k = 0; k < P && own; k++)
		said((size_t)k * own, own);
	const size_t rest = sum.size() - (size_t)P * own;
	for (int s = 0; s < P; s++) {
		const base::ByteRange sl = base::slice_of(rest, s, P);
		said((size_t)P * own + sl.at, sl.size);
	}
	return h;
}
inline uint64_t hidden(uint64_t acc) { return mix64(acc, 0x41dd); }
inline uint64_t head_input(uint64_t acc) { return mix64(acc, 0x4ead); }
inline uint64_t next_state(uint64_t state, uint64_t acc) { return mix64(state, acc); }

// the best token of the rows of the head shard q of S has, of the head's input (its bytes' digest)
inline base::BestToken head(uint64_t input, int q, int S, int vocab)
{
	const uint64_t h = mix64(mix64(input, 0x7031), (uint64_t)q);
	const int chunk = vocab / (S < 1 ? 1 : S);
	return base::BestToken{ (int32_t)(h % (uint64_t)chunk) + q * chunk, (float)((h >> 40) & 0xffff) / 65536.0f };
}

}	// namespace fake_model

}	// namespace simulator
