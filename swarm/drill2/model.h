// The drill's made-up model: everything a step gives is a hash of what went in, so that any node
// computing a seat's step gives the same bits, a state that missed anything gives other bits, and
// the tokens do not depend on timing. Used by the nodes' compute side (fake.cpp) and by the
// reference that computes a whole conversation in one place (checks.cpp).
//
// A seat's state of a conversation is a hash, at first of the seat. A step's input (its position,
// its tokens, what the group before handed on) is the same on every seat of a group. At each sync a
// seat's part is a hash of its state and of the step so far; the sum is a hash of the parts in rank
// order (a value of a part's size that says it). What the group hands on is a hash of the step at its end, the same on every seat; a seat's
// state takes the step in. In the last group a step whose head runs has one more sync: a seat's part
// is the best token of its rows and its logit, and the best of the parts is the step's token.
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

// of a value's bytes: their number and their first 64
inline uint64_t digest(const char *p, size_t n)
{
	uint64_t h = 0x84222325cbf29ce4ULL ^ n;
	for (size_t i = 0; i + 8 <= n && i < 64; i += 8) {
		uint64_t x;
		memcpy(&x, p + i, 8);
		h = mix64(h, x);
	}
	return h;
}
inline uint64_t digest(const std::vector<char> &d) { return digest(d.data(), d.size()); }

// a value of n bytes that says h
inline std::vector<char> bytes(uint64_t h, size_t n)
{
	std::vector<char> d(n < 8 ? 8 : n, 0);
	memcpy(d.data(), &h, 8);
	return d;
}
inline uint64_t digest_of_bytes(uint64_t h, size_t n)
{
	char buf[64] = {};
	memcpy(buf, &h, 8);
	n = n < 8 ? 8 : n;
	uint64_t d = 0x84222325cbf29ce4ULL ^ n;
	for (size_t i = 0; i + 8 <= n && i < 64; i += 8) {
		uint64_t x;
		memcpy(&x, buf + i, 8);
		d = mix64(d, x);
	}
	return d;
}

inline uint64_t state0(int seat, uint32_t conv) { return mix64(mix64(0x5ea7, (uint64_t)seat), conv); }

// the step's input: hidden_digest is 0 for group 0
inline uint64_t input(int32_t pos, const std::vector<int32_t> &tokens, uint64_t hidden_digest)
{
	uint64_t d = mix64(0x1297, (uint64_t)pos);
	for (int32_t t : tokens)
		d = mix64(d, (uint64_t)(uint32_t)t);
	return mix64(d, hidden_digest);
}
inline uint64_t part(uint64_t state, uint64_t acc, int sync) { return mix64(mix64(state, acc), (uint64_t)sync); }
inline uint64_t hidden(uint64_t acc) { return mix64(acc, 0x41dd); }
inline uint64_t next_state(uint64_t state, uint64_t acc) { return mix64(state, acc); }

struct Best {
	int32_t token;
	float logit;
};
// the best token of the rows of the head a seat of that rank has
inline Best head(uint64_t acc, int rank, int P, int vocab)
{
	const uint64_t h = mix64(mix64(acc, 0x7031), (uint64_t)rank);
	const int chunk = vocab / (P < 1 ? 1 : P);
	return Best{ (int32_t)(h % (uint64_t)chunk) + rank * chunk, (float)((h >> 40) & 0xffff) / 65536.0f };
}

}	// namespace model
