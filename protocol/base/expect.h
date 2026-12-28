// A precondition that the code checks: PROTOCOL_EXPECT(condition). Whoever calls a function without what it requires
// has a defect. The process says where and ends at once (std::abort), as a node that is killed does: what it would go
// on to do cannot be told. It is checked in every build.
#pragma once
#include <cstdio>
#include <cstdlib>

namespace protocol {

[[noreturn]] inline void fail_expectation(const char *condition, const char *file, int line)
{
	std::fprintf(stderr, "%s:%d: the protocol expects %s\n", file, line, condition);
	std::abort();
}

}  // namespace protocol

#define PROTOCOL_EXPECT(condition) \
	((condition) ? (void)0 : ::protocol::fail_expectation(#condition, __FILE__, __LINE__))
