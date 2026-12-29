// Tests of a program's options (common/options.h): what is given, what is not, and what is refused.
#include "common/options.h"

#include <stdexcept>
#include <string>
#include <vector>

#include "common/numbers.h"
#include "tests/check.h"

using common::Options;

namespace {

// The options of these words after the program's name. --plan, --id and --timeout are known.
Options options_of(std::vector<std::string> words)
{
	std::vector<char *> argv = { nullptr };
	for (std::string &word : words)
		argv.push_back(word.data());
	return Options(common::narrow<int>(argv.size()), argv.data(), { "--plan", "--id", "--timeout" });
}

}  // namespace

TEST(options_give_each_value_or_what_stands_for_none)
{
	const Options options = options_of({ "--id", "7", "--plan", "a b", "--timeout", "0.5" });
	CHECK(options.text("--plan") == "a b" && options.number("--id", -1) == 7 &&
		options.number("--timeout", 600.0) == 0.5);
	const Options none = options_of({});
	CHECK(none.text("--plan").empty() && none.number("--id", -1) == -1 && none.number("--timeout", 600.0) == 600);
}

// A name that is not known, an option twice, one without its value, and a value that is not wholly a number.
TEST(options_refuse_what_is_no_option_and_what_is_no_number)
{
	CHECK_THROWS(options_of({ "--id", "7", "--seed", "1" }), std::invalid_argument);
	CHECK_THROWS(options_of({ "--id", "7", "--id", "8" }), std::invalid_argument);
	CHECK_THROWS(options_of({ "--plan", "p", "--id" }), std::invalid_argument);
	CHECK_THROWS(options_of({ "--id", "7x" }).number("--id", -1), std::invalid_argument);
	CHECK_THROWS(options_of({ "--id", "" }).number("--id", -1), std::invalid_argument);
	CHECK_THROWS(options_of({ "--timeout", "soon" }).number("--timeout", 600.0), std::invalid_argument);
}
