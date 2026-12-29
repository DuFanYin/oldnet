// A precondition that the code checks: expect(condition). Whoever calls a function without what it requires has a
// defect. The process says where and ends at once (std::abort), as a node that is killed does: what it would go on to
// do cannot be told. It is checked in every build.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <source_location>

namespace common {

[[noreturn]] inline void fail_expectation(const std::source_location &where)
{
	std::fprintf(stderr, "%s:%u: %s expects what does not hold\n", where.file_name(), where.line(),
		where.function_name());
	std::abort();
}

constexpr void expect(bool condition, const std::source_location &where = std::source_location::current())
{
	if (!condition) [[unlikely]]
		fail_expectation(where);
}

}  // namespace common
