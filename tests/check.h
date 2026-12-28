// The test framework. TEST(name) defines a test and registers it. A program (tests/main.cpp) runs the tests of its
// files in link order (tests/CMakeLists.txt), and those of one file in the order they are defined.
//
// CHECK(c) or CHECK(c, what): if c is false, it prints the file, the line, c and what, and ends the test by throwing
// Failed, even from inside a helper. Use it only on the test's own thread and in its own process. CHECK_THROWS(expr,
// Type): expr throws a Type.
//
// A test that throws a std::exception has failed too. The other tests still run.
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

inline int checks = 0;
inline int failed_checks = 0;  // failed checks, and tests that threw

struct Failed {};  // not a std::exception, so that the code under test does not catch it

inline void failed(const char *file, int line, std::string_view c, const std::string &what = {})
{
	failed_checks++;
	std::println("  FAILED {}:{}: {}{}{}", file, line, c, what.empty() ? "" : ": ", what);
}

// Returns the exit status: 1 if a test failed.
inline int run(const std::string &program)
{
	int failed_tests = 0;
	for (const Test &t : registered()) {
		const int before = failed_checks;
		try {
			t.run();
		} catch (const Failed &) {
		} catch (const std::exception &e) {
			failed_checks++;
			std::println("  FAILED: threw {}", e.what());
		}
		failed_tests += failed_checks != before;
		std::println("{} {}", failed_checks == before ? "ok    " : "FAILED", t.name);
		fflush(stdout);
	}
	std::println("{}: {} tests, {} checks, {} failed", program, registered().size(), checks, failed_tests);
	return failed_tests ? 1 : 0;
}

}  // namespace tests

#define TEST(name) \
	static void test_##name(); \
	static const tests::Register register_##name(#name, test_##name); \
	static void test_##name()

#define CHECK(c, ...) \
	do { \
		tests::checks++; \
		if (!(c)) { \
			tests::failed(__FILE__, __LINE__, #c __VA_OPT__(, ) __VA_ARGS__); \
			throw tests::Failed{}; \
		} \
	} while (0)

#define CHECK_THROWS(expr, Type) \
	do { \
		tests::checks++; \
		bool threw = false; \
		try { \
			(void)(expr); \
		} catch (const Type &) { \
			threw = true; \
		} \
		if (!threw) { \
			tests::failed(__FILE__, __LINE__, #expr " throws " #Type); \
			throw tests::Failed{}; \
		} \
	} while (0)
