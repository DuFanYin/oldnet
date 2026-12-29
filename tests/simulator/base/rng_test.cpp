// Tests of the simulator's random numbers (simulator/base/rng.h). Every draw of a recorded run comes from them, so what
// they give is written down here.
#include <cstdint>
#include <vector>

#include "simulator/base/rng.h"
#include "tests/check.h"

namespace simulator {

// A negative number is extended by its sign, and one without a sign by zeros.
TEST(rng_mixes_a_number_of_any_type_as_its_64_bits)
{
	CHECK_EQ(mix64(1, 7), 0x8e64bfa85c308c9aULL);
	CHECK_EQ(mix64(1, uint64_t{ 7 }), 0x8e64bfa85c308c9aULL);
	CHECK_EQ(mix64(1, -1), 0xd6967248fbe68cc3ULL);
	CHECK_EQ(mix64(1, uint32_t{ 0xffffffff }), 0x7733e303daa50d77ULL);
	CHECK_EQ(mix64(1, uint8_t{ 254 }), 0x0a507dda9b4a30d7ULL);
}

TEST(rng_gives_the_numbers_written_down)
{
	Rng random(1);
	for (int digit : { 5, 9, 0, 5, 1, 8, 5, 3 })
		CHECK_EQ(below(random.next(), 10), digit);
}

TEST(rng_draws_a_number_below_a_count_from_all_64_bits)
{
	CHECK_EQ(below(0, 1), 0);
	CHECK_EQ(below(~0ULL, 7), 1);
	CHECK_EQ(below(~0ULL, 2147483647), 3);
	CHECK_EQ(below(1ULL << 63, 2147483647), 2);
}

}  // namespace simulator
