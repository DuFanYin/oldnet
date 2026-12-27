// Tests of the byte formats (protocol/base/formats.h): each value decodes to what was encoded, and malformed bytes are
// rejected.
#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/base/formats.h"
#include "tests/check.h"

using namespace protocol;

TEST(formats_request_decodes_to_what_was_encoded)
{
	const Request request{ .id = { 640, 7 }, .n_gen = 32, .chunk_len = 8, .prompt = { 1, 2, 3, 151643 } };
	const std::vector<char> bytes = encode_request(request);
	CHECK(bytes.size() == 20 + 16);
	CHECK(decode_request(bytes) == request);
	const Request no_prompt{ .id = { 640, 8 }, .n_gen = 1, .chunk_len = 8, .prompt = {} };
	CHECK(encode_request(no_prompt).size() == 20);
	CHECK(decode_request(encode_request(no_prompt)) == no_prompt);
	// a prompt length that does not match the bytes, either way, or is negative
	CHECK(!decode_request({}));
	CHECK(!decode_request(std::vector<char>(bytes.begin(), bytes.end() - 1)));
	std::vector<char> longer = bytes;
	longer.resize(bytes.size() + 4);
	CHECK(!decode_request(longer));
	std::vector<char> negative = bytes;
	negative[19] = (char)0x80;
	CHECK(!decode_request(negative));
}

TEST(formats_token_decodes_to_what_was_encoded)
{
	CHECK(encode_token(151643).size() == 4);
	for (int32_t token : { 151643, no_token })
		CHECK(decode_token(encode_token(token)) == token);
	for (size_t size : { 0, 3, 5 })
		CHECK(!decode_token(std::vector<char>(size)));
}

TEST(formats_stage_output_decodes_to_what_was_encoded)
{
	const std::vector<char> hidden{ 'a', 'b', 'c', 'd', 'e' };
	const std::vector<int32_t> tokens{ 7, -1, 151643 };
	const std::vector<char> bytes = encode_stage_output(tokens, hidden);
	CHECK(bytes.size() == 4 + 12 + 5);
	const std::optional<StageOutput> decoded = decode_stage_output(bytes);
	CHECK(decoded && decoded->tokens == tokens);
	CHECK(std::vector<char>(decoded->hidden_state.begin(), decoded->hidden_state.end()) == hidden);
	CHECK(decoded->hidden_state.data() == bytes.data() + 16);  // a view, not a copy
	// no tokens, no hidden state
	const std::vector<char> nothing = encode_stage_output({}, {});
	CHECK(nothing.size() == 4);
	const std::optional<StageOutput> decoded_nothing = decode_stage_output(nothing);
	CHECK(decoded_nothing && decoded_nothing->tokens.empty() && decoded_nothing->hidden_state.empty());
	const std::vector<char> only_tokens = encode_stage_output(tokens, {});
	const std::optional<StageOutput> decoded_tokens = decode_stage_output(only_tokens);
	CHECK(decoded_tokens && decoded_tokens->tokens == tokens && decoded_tokens->hidden_state.empty());
	// malformed: shorter than the count, a count past the bytes, a negative count
	CHECK(!decode_stage_output({}) && !decode_stage_output(std::vector<char>(3)));
	CHECK(!decode_stage_output(std::vector<char>(bytes.begin(), bytes.begin() + 15)));
	std::vector<char> negative = bytes;
	negative[3] = (char)0x80;
	CHECK(!decode_stage_output(negative));
}
