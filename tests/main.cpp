// The main of every test program (tests/CMakeLists.txt): it runs the tests that its files registered (tests/check.h),
// or only those named in its arguments. --list prints their names.
#include <print>
#include <string>
#include <string_view>
#include <vector>

#include "tests/check.h"

int main(int argc, char **argv)
{
	const std::string path = argv[0];
	const std::vector<std::string_view> names(argv + 1, argv + argc);
	if (names == std::vector<std::string_view>{ "--list" }) {
		for (const tests::Test &test : tests::registered_tests())
			std::println("{}", test.name);
		return 0;
	}
	return tests::run(path.substr(path.rfind('/') + 1), names);
}
