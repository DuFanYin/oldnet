// Tests of a requester's number by the clock (runtime/requester/number.h).
#include "runtime/requester/number.h"

#include <cstdint>

#include "tests/check.h"

using namespace runtime;

// Each number is higher than the one taken before it, by this process or another.
TEST(number_by_clock_is_higher_each_time)
{
	const uint32_t first = wait_for_clock_number();
	CHECK(wait_for_clock_number() > first);
}
