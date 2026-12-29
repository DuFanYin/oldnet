// Tests of a requester's prompt file (runtime/requester/token_files.h).
#include "runtime/requester/token_files.h"

#include <unistd.h>

#include <cstdint>
#include <fstream>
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
