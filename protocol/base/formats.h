// Byte formats of the values whose content the protocol reads. Every field is a little-endian int32.
#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "common/numbers.h"
#include "protocol/base/bytes.h"
#include "protocol/base/names.h"

namespace protocol {

constexpr size_t field_bytes = 4;

// Encoded as the number of the step's tokens, the tokens, then the hidden state.
struct StageOutput {
	std::vector<int32_t> tokens;
	std::span<const char> hidden_state;  // points into the decoded bytes: valid only while they are
};

inline std::vector<char> encode_stage_output(const std::vector<int32_t> &tokens, std::span<const char> hidden_state)
{
	std::vector<char> bytes;
	bytes.reserve(field_bytes * (1 + tokens.size()) + hidden_state.size());
	append_int(bytes, common::narrow<int32_t>(tokens.size()));
	for (int32_t token : tokens)
		append_int(bytes, token);
	bytes.insert(bytes.end(), hidden_state.begin(), hidden_state.end());
	return bytes;
}

// nullopt: there is no token count, or it is negative or exceeds the bytes.
inline std::optional<StageOutput> decode_stage_output(const std::vector<char> &bytes)
{
	if (bytes.size() < field_bytes)
		return std::nullopt;
	const int32_t count = read_int(bytes, 0);
	if (count < 0 || static_cast<size_t>(count) > bytes.size() / field_bytes - 1)
		return std::nullopt;
	const size_t hidden_offset = field_bytes * (1 + static_cast<size_t>(count));
	StageOutput output;
	for (size_t offset = field_bytes; offset < hidden_offset; offset += field_bytes)
		output.tokens.push_back(read_int(bytes, offset));
	output.hidden_state = std::span<const char>(bytes).subspan(hidden_offset);
	return output;
}

inline std::vector<char> encode_token(int32_t token)
{
	std::vector<char> bytes;
	append_int(bytes, token);
	return bytes;
}

inline std::optional<int32_t> decode_token(const std::vector<char> &bytes)
{
	if (bytes.size() != field_bytes)
		return std::nullopt;
	return read_int(bytes, 0);
}

// The fields before the prompt's tokens: requester, number, n_gen, chunk_len, prompt length.
constexpr size_t request_header_bytes = 5 * field_bytes;

inline std::vector<char> encode_request(const Request &request)
{
	std::vector<char> bytes;
	append_int(bytes, request.id.requester);
	append_int(bytes, static_cast<int32_t>(request.id.number));
	append_int(bytes, request.n_gen);
	append_int(bytes, request.chunk_len);
	append_int(bytes, common::narrow<int32_t>(request.prompt.size()));
	for (int32_t token : request.prompt)
		append_int(bytes, token);
	return bytes;
}

// The most bytes of a request that the group serves: its prompt has at most n_ctx tokens (request_fits).
constexpr uint64_t max_request_bytes(int n_ctx)
{
	return request_header_bytes + field_bytes * static_cast<uint64_t>(n_ctx);
}

// nullopt: the bytes are fewer than the fields, or the prompt length does not match them.
inline std::optional<Request> decode_request(const std::vector<char> &bytes)
{
	if (bytes.size() < request_header_bytes)
		return std::nullopt;
	Request request{
		.id = { .requester = read_int(bytes, 0), .number = static_cast<uint32_t>(read_int(bytes, 4)) },
		.n_gen = read_int(bytes, 8),
		.chunk_len = read_int(bytes, 12),
		.prompt = {},
	};
	const int32_t prompt_length = read_int(bytes, 16);
	if (prompt_length < 0 ||
		bytes.size() != request_header_bytes + field_bytes * static_cast<size_t>(prompt_length))
		return std::nullopt;
	for (size_t offset = request_header_bytes; offset < bytes.size(); offset += field_bytes)
		request.prompt.push_back(read_int(bytes, offset));
	return request;
}

}  // namespace protocol
