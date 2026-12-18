// What every test program under tests/ is made of. TEST(name) defines a test and registers it; the program
// (tests/main.cpp) runs them in the order their files define them, the files in the program's link order
// (tests/CMakeLists.txt). CHECK(c) counts a check; if c is false it says the file, the line and c (and what, given:
// CHECK(c, what)) and ends the test, from wherever in it the check is (a helper, a lambda), since what follows a check
// that failed would only fail on from it: it throws Failed, which is no std::exception, so that nothing under test
// takes it for one of its own; a check is made on the test's thread, in its process. CHECK_THROWS(expr, Type) is a
// check that expr throws a Type. A test that throws anything else has failed too; the other tests still run. At the
// end: the tests, the checks and how many tests failed; the exit status is 1 if any did.
#pragma once
#include <cstdio>
#include <exception>
#include <print>
#include <string>
#include <string_view>
#include <vector>

namespace tests {

struct Test {
	const char *name;
	void (*run)();
};

inline std::vector<Test> &registered()
{
	static std::vector<Test> all;
	return all;
}

struct Register {
	Register(const char *name, void (*run)()) { registered().push_back({ name, run }); }
};

inline int checks = 0;		// counted
inline int failures = 0;	// checks that failed, and tests that threw

struct Failed {};		// a check failed: its test ends (run)

inline void failed(const char *file, int line, std::string_view c, const std::string &what = {})
{
	failures++;
	std::println("  FAILED {}:{}: {}{}{}", file, line, c, what.empty() ? "" : ": ", what);
}

// every test registered, a line each; the exit status
inline int run(const std::string &program)
{
	int failed_tests = 0;
	for (const Test &t : registered()) {
		const int before = failures;
		try {
			t.run();
		} catch (const Failed &) {
		} catch (const std::exception &e) {
			failures++;
			std::println("  FAILED: threw {}", e.what());
		}
		failed_tests += failures != before;
		std::println("{} {}", failures == before ? "ok    " : "FAILED", t.name);
		fflush(stdout);
	}
	std::println("{}: {} tests, {} checks, {} failed", program, registered().size(), checks, failed_tests);
	return failed_tests ? 1 : 0;
}

}	// namespace tests

#define TEST(name)                                                          \
	static void test_##name();                                          \
	static const tests::Register register_##name(#name, test_##name); \
	static void test_##name()

#define CHECK(c, ...)                                                          \
	do {                                                                   \
		tests::checks++;                                               \
		if (!(c)) {                                                    \
			tests::failed(__FILE__, __LINE__, #c __VA_OPT__(, ) __VA_ARGS__); \
			throw tests::Failed{};                                 \
		}                                                              \
	} while (0)

#define CHECK_THROWS(expr, Type)                                                         \
	do {                                                                             \
		tests::checks++;                                                         \
		bool threw = false;                                                      \
		try {                                                                    \
			(void)(expr);                                                    \
		} catch (const Type &) {                                                 \
			threw = true;                                                    \
		}                                                                        \
		if (!threw) {                                                            \
			tests::failed(__FILE__, __LINE__, #expr " throws " #Type);       \
			throw tests::Failed{};                                           \
		}                                                                        \
	} while (0)
