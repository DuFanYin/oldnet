// Byte formats of the values whose content the protocol reads: a stage's output, a token, a request. Every field is a
// little-endian int32. All other values are opaque bytes to the protocol.
#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "protocol/base/bytes.h"
#include "protocol/base/names.h"

namespace protocol {

// Stage output H(g, i): the step's token count, its tokens, then the hidden state (the last stage's: the head's input).
struct Handed {
	std::vector<int32_t> tokens;
	std::span<const char> hidden;	// view into the decoded bytes; valid only while they are
};

inline std::vector<char> encode_handed(const std::vector<int32_t> &tokens, std::span<const char> hidden)
{
	std::vector<char> b;
	b.reserve(4 + 4 * tokens.size() + hidden.size());
	put_int(b, (int32_t)tokens.size());
	for (int32_t t : tokens)
		put_int(b, t);
	b.insert(b.end(), hidden.begin(), hidden.end());
	return b;
}

// False if the token count is negative or exceeds the bytes.
inline bool decode_handed(const std::vector<char> &b, Handed &h)
{
	if (b.size() < 4 || int_at(b, 0) < 0 || (size_t)int_at(b, 0) > (b.size() - 4) / 4)
		return false;
	const size_t T = (size_t)int_at(b, 0);
	h.tokens.resize(T);
	for (size_t k = 0; k < T; k++)
		h.tokens[k] = int_at(b, 4 + 4 * k);
	h.hidden = std::span<const char>(b).subspan(4 + 4 * T);
	return true;
}

// Token Y(i): one int32 (no_token for a prompt chunk that yields none).
inline std::vector<char> encode_token(int32_t token)
{
	std::vector<char> b;
	put_int(b, token);
	return b;
}

inline bool decode_token(const std::vector<char> &b, int32_t &token)
{
	if (b.size() != 4)
		return false;
	token = int_at(b, 0);
	return true;
}

// Request: requester, number, n_gen, chunk_len, prompt length, then the prompt's tokens.
inline std::vector<char> encode_request(const Request &r)
{
	std::vector<char> b;
	for (int32_t v : { r.id.requester, (int32_t)r.id.number, r.n_gen, r.chunk_len, (int32_t)r.prompt.size() })
		put_int(b, v);
	for (int32_t t : r.prompt)
		put_int(b, t);
	return b;
}

inline bool decode_request(const std::vector<char> &b, Request &r)
{
	if (b.size() < 20)
		return false;
	r.id = RequestId{ int_at(b, 0), (uint32_t)int_at(b, 4) };
	r.n_gen = int_at(b, 8);
	r.chunk_len = int_at(b, 12);
	const int32_t m = int_at(b, 16);
	if (m < 0 || b.size() != 20 + 4 * (size_t)m)
		return false;
	r.prompt.resize((size_t)m);
	for (int32_t k = 0; k < m; k++)
		r.prompt[(size_t)k] = int_at(b, 20 + 4 * (size_t)k);
	return true;
}

}	// namespace protocol
