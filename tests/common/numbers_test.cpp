// Tests of a number as another type of number (common/numbers.h).
#include "common/numbers.h"

#include <cstdint>
#include <limits>

#include "tests/aborts.h"
#include "tests/check.h"

using namespace common;

TEST(narrow_gives_the_number_when_the_type_holds_it)
{
	CHECK_EQ(narrow<uint8_t>(255), 255);
	CHECK_EQ(narrow<int32_t>(uint64_t{ 7 }), 7);
	CHECK_EQ(narrow<uint32_t>(int64_t{ 1 } << 31), 2147483648u);
	CHECK_EQ(narrow<int>(std::numeric_limits<int64_t>::min() >> 32), std::numeric_limits<int>::min());
	static_assert(narrow<uint16_t>(65535) == 65535);
}

TEST(narrow_ends_the_process_when_the_type_cannot_hold_the_number)
{
	const int large = 256, negative = -1;
	CHECK(tests::aborts([&] { (void)narrow<uint8_t>(large); }));
	CHECK(tests::aborts([&] { (void)narrow<uint64_t>(negative); }));
	CHECK(tests::aborts([&] { (void)narrow<int32_t>(uint32_t{ 1 } << 31); }));
	CHECK(!tests::aborts([&] { (void)narrow<int64_t>(negative); }));
}

TEST(ratio_divides_whole_numbers_as_floating_numbers)
{
	CHECK_EQ(ratio(1, 4), 0.25);
	CHECK_EQ(ratio(-3, uint64_t{ 2 }), -1.5);
	CHECK_EQ(ratio(uint64_t{ 1 } << 40, 1 << 20), 1048576.0);
}

TEST(mebibytes_as_bytes)
{
	CHECK_EQ(mib_to_bytes(16), 16777216u);
	CHECK_EQ(mib_to_bytes(0.5), 524288u);
}

TEST(nanoseconds_as_seconds_and_as_milliseconds)
{
	CHECK_EQ(ns_to_s(uint64_t{ 2'500'000'000 }), 2.5);
	CHECK_EQ(ns_to_ms(uint64_t{ 2'500'000 }), 2.5);
	CHECK_EQ(ns_to_s(int64_t{ -500'000'000 }), -0.5);
	CHECK_EQ(s_to_ns(2.5), 2'500'000'000);
	CHECK_EQ(ms_to_ns(0.0000019), 1);
}
