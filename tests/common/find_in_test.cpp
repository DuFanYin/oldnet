// Tests of finding a map's entry (common/find_in.h).
#include "common/find_in.h"

#include <map>
#include <string>
#include <type_traits>

#include "tests/check.h"

using namespace common;

TEST(find_in_gives_the_entry_itself_or_null)
{
	std::map<std::string, int> numbers = { { "one", 1 } };
	*find_in(numbers, "one") = 11;
	CHECK(numbers["one"] == 11 && !find_in(numbers, "two") && numbers.size() == 1);
	const std::map<std::string, int> &fixed = numbers;
	static_assert(std::is_same_v<decltype(find_in(fixed, "one")), const int *>);
	CHECK(*find_in(fixed, "one") == 11);
}
