// Tests of the value byte formats (protocol/base/formats.h): each value decodes to what was encoded, and malformed bytes
// are rejected.
#include <cstdint>
#include <vector>

#include "protocol/base/formats.h"
#include "tests/check.h"

using namespace protocol;

TEST(formats_request)
{
	const Request r{ RequestId{ 640, 7 }, 32, 8, { 1, 2, 3, 151643 } };
	Request back;
	const std::vector<char> b = encode_request(r);
	CHECK(b.size() == 20 + 16 && decode_request(b, back) && back == r);
	CHECK(!decode_request(std::vector<char>(b.begin(), b.end() - 1), back) && !decode_request({}, back));
	// a prompt length that disagrees with the bytes, either way
	std::vector<char> longer = b;
	longer.resize(b.size() + 4);
	CHECK(!decode_request(longer, back));
	const std::vector<char> empty = encode_request(Request{ RequestId{ 640, 8 }, 1, 8, {} });
	CHECK(empty.size() == 20 && decode_request(empty, back) && back.prompt.empty() && back.id.number == 8);
}

TEST(formats_token)
{
	int32_t token = 0;
	CHECK(encode_token(151643).size() == 4 && decode_token(encode_token(151643), token) && token == 151643);
	CHECK(decode_token(encode_token(no_token), token) && token == no_token);
	CHECK(!decode_token({}, token) && !decode_token(std::vector<char>(3), token) && !decode_token(std::vector<char>(5), token) && token == no_token);
}

TEST(formats_handed)
{
	const std::vector<char> hidden{ 'a', 'b', 'c', 'd', 'e' };
	const std::vector<int32_t> tokens{ 7, -1, 151643 };
	const std::vector<char> b = encode_handed(tokens, hidden);
	Handed h;
	CHECK(b.size() == 4 + 12 + 5 && decode_handed(b, h) && h.tokens == tokens && std::vector<char>(h.hidden.begin(), h.hidden.end()) == hidden);
	CHECK(h.hidden.data() == b.data() + 16);	// a view, not a copy
	// no tokens, no hidden state
	const std::vector<char> none = encode_handed({}, {});
	CHECK(none.size() == 4 && decode_handed(none, h) && h.tokens.empty() && h.hidden.empty());
	const std::vector<char> only_tokens = encode_handed(tokens, {});
	CHECK(decode_handed(only_tokens, h) && h.tokens == tokens && h.hidden.empty());
	// malformed: shorter than the count, a count past the bytes, a negative count
	CHECK(!decode_handed({}, h) && !decode_handed(std::vector<char>(3), h));
	CHECK(!decode_handed(std::vector<char>(b.begin(), b.begin() + 15), h));
	std::vector<char> negative = b;
	negative[3] = (char)0x80;
	CHECK(!decode_handed(negative, h));
}
