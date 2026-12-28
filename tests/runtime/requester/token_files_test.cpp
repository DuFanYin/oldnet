// Tests of a requester's two files (runtime/requester/token_files.h).
#include "runtime/requester/token_files.h"

#include <unistd.h>

#include <cstdint>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "tests/check.h"

using namespace runtime;

namespace {

// A file of this text, which is removed with it.
struct TextFile {
	const std::string path = "/tmp/runtime-tests-tokens-" + std::to_string(getpid());
	explicit TextFile(const std::string &text) { std::ofstream(path) << text; }
	~TextFile() { unlink(path.c_str()); }
	std::string text() const
	{
		std::ifstream file(path);
		return { std::istreambuf_iterator<char>(file), {} };
	}
};

}  // namespace

// A prompt is its numbers and nothing else: a word that is no number is not skipped, and does not end the prompt.
TEST(prompt_is_read_whole_or_refused)
{
	const std::vector<int32_t> three = { 1, 22, 333 };
	CHECK(read_prompt(TextFile("1 22\n333\n").path) == three);
	CHECK(read_prompt(TextFile("").path).empty());
	CHECK_THROWS(read_prompt(TextFile("1 22 x 333\n").path), std::runtime_error);
	CHECK_THROWS(read_prompt(TextFile("1 2.5\n").path), std::runtime_error);
	CHECK_THROWS(read_prompt("/tmp/runtime-tests-no-such-prompt"), std::runtime_error);
}

// The tokens are one line. A file that does not take them is not left for whole in silence.
TEST(tokens_are_written_whole_or_refused)
{
	const TextFile file("");
	write_tokens(file.path, { 5, 0, 17 });
	CHECK(file.text() == "tokens 5 0 17\n");
	write_tokens(file.path, {});
	CHECK(file.text() == "tokens\n");
	CHECK_THROWS(write_tokens("/dev/full", { 5 }), std::runtime_error);
	CHECK_THROWS(write_tokens("/tmp/runtime-tests-no-such-dir/tokens", { 5 }), std::runtime_error);
}
