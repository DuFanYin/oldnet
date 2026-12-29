// Tests of the array found by an enumeration's values (common/enum_array.h).
#include "common/enum_array.h"

#include <array>
#include <cstdint>

#include "tests/check.h"

using namespace common;

namespace {

enum class Colour : uint8_t { red, green, blue };

}  // namespace

TEST(enum_array_holds_an_item_for_each_value)
{
	EnumArray<Colour, int, 3> counts;
	CHECK(counts[Colour::red] == 0 && counts[Colour::blue] == 0);
	counts[Colour::green] = 5;
	counts[Colour::blue]++;
	CHECK((counts.items == std::array{ 0, 5, 1 }));
	const EnumArray<Colour, int, 3> same{ { 0, 5, 1 } };
	CHECK(counts == same && same[Colour::green] == 5);
}
