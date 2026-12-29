// The test framework. TEST(name) defines a test and registers it. A program (tests/main.cpp) runs the tests of its
// files in link order (tests/CMakeLists.txt), and those of one file in the order they are defined.
//
// CHECK(c) or CHECK(c, what): if c is false, it prints the file, the line, c and what, and ends the test by throwing
// Failed, even from inside a helper. CHECK_EQ(a, b) or CHECK_EQ(a, b, what): that they are equal; it prints both. Use
// them only on the test's own thread and in its own process. CHECK_THROWS(expr, Type): expr throws a Type.
//
// A test that throws a std::exception has failed too. The other tests still run.
#pragma once
#include <algorithm>
#include <cstdio>
#include <exception>
#include <format>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace tests {

struct Test {
	const char *name;
	void (*run)();
};

inline std::vector<Test> &registered_tests()
{
	static std::vector<Test> all;
	return all;
}

struct Register {
	Register(const char *name, void (*run)()) { registered_tests().push_back({ name, run }); }
};

inline int check_count = 0;
inline int failure_count = 0;  // failed checks, and tests that threw

struct Failed {};  // not a std::exception, so that the code under test does not catch it

[[noreturn]] inline void fail(const char *file, int line, std::string_view check, std::string_view what = {})
{
	failure_count++;
	std::println("  FAILED {}:{}: {}{}{}", file, line, check, what.empty() ? "" : ": ", what);
	throw Failed{};
}

// ---- CHECK_EQ

template <class T> constexpr bool is_optional = false;
template <class T> constexpr bool is_optional<std::optional<T>> = true;

template <class T> std::string text_of(const T &value)
{
	if constexpr (is_optional<T>)
		return value ? text_of(*value) : "nullopt";
	else if constexpr (std::is_enum_v<T>)
		return std::format("{}", std::to_underlying(value));
	else if constexpr (std::formattable<T, char>)
		return std::format("{}", value);
	else
		return "(no text)";
}

// Integers that std::cmp_equal takes.
template <class T> constexpr bool is_number =
	std::is_integral_v<T> && !std::is_same_v<T, bool> && !std::is_same_v<T, char>;

template <class A, class B> bool are_equal(const A &a, const B &b)
{
	if constexpr (is_number<A> && is_number<B>)
		return std::cmp_equal(a, b);
	else
		return a == b;
}

// Both values as text. nullopt: they are equal.
template <class A, class B> std::optional<std::string> find_difference(const A &a, const B &b)
{
	if (are_equal(a, b))
		return std::nullopt;
	return std::format("{} and {}", text_of(a), text_of(b));
}

// ---- the program

// Runs the tests with these names, or all if there are none. Returns the exit status: 1 if a test failed, 2 if there is
// no test of one of the names.
inline int run(const std::string &program, std::span<const std::string_view> names)
{
	for (const std::string_view name : names)
		if (std::ranges::none_of(registered_tests(), [&](const Test &test) { return test.name == name; })) {
			std::println(stderr, "{}: no test {} (--list prints them)", program, name);
			return 2;
		}
	int run_count = 0;
	int failed_count = 0;
	for (const Test &test : registered_tests()) {
		if (!names.empty() && !std::ranges::contains(names, std::string_view(test.name)))
			continue;
		const int failures_before = failure_count;
		try {
			test.run();
		} catch (const Failed &) {
		} catch (const std::exception &error) {
			failure_count++;
			std::println("  FAILED: threw {}", error.what());
		}
		const bool has_failed = failure_count != failures_before;
		run_count++;
		failed_count += has_failed;
		std::println("{} {}", has_failed ? "FAILED" : "ok    ", test.name);
		std::fflush(stdout);
	}
	std::println("{}: {} tests, {} checks, {} failed", program, run_count, check_count, failed_count);
	return failed_count ? 1 : 0;
}

}  // namespace tests

#define TEST(name) \
	static void test_##name(); \
	static const tests::Register register_##name(#name, test_##name); \
	static void test_##name()

#define CHECK(c, ...) \
	do { \
		tests::check_count++; \
		if (!(c)) \
			tests::fail(__FILE__, __LINE__, #c __VA_OPT__(, ) __VA_ARGS__); \
	} while (0)

#define CHECK_EQ(a, b, ...) \
	do { \
		tests::check_count++; \
		if (const auto check_eq_difference = tests::find_difference(a, b)) \
			tests::fail(__FILE__, __LINE__, #a " == " #b, \
				*check_eq_difference __VA_OPT__(+std::string(": ").append(__VA_ARGS__))); \
	} while (0)

#define CHECK_THROWS(expr, Type) \
	do { \
		tests::check_count++; \
		bool has_thrown = false; \
		try { \
			[&]() -> decltype(auto) { return expr; }(); \
		} catch (const Type &) { \
			has_thrown = true; \
		} \
		if (!has_thrown) \
			tests::fail(__FILE__, __LINE__, #expr " throws " #Type); \
	} while (0)
