// Tests of the provider slots (protocol/exchange/provider_slots.h): their number limits the nodes asked at once, and a
// node keeps its slot until nothing more can come from its last ask.
#include <cstdint>
#include <format>

#include "protocol/base/settings.h"
#include "protocol/exchange/fetch_table.h"
#include "protocol/exchange/provider_slots.h"
#include "tests/check.h"
#include "tests/protocol/exchange/fetch_table_fixture.h"

using namespace protocol;
using namespace fetch_table_fixture;

// With two slots, the two nodes asked take them and may be asked again, and a third node may not be asked while both
// are taken. A slot is free a fixed time after its node was last asked, not a moment sooner. Asking again starts that
// time anew.
TEST(provider_slots_are_taken_when_a_node_is_asked_and_expire_by_time)
{
	ProviderSlots slots(2);
	CHECK(slots.can_ask(7, 100) && slots.taken_count(100) == 0);
	slots.take_slot(7, 100, 450);
	slots.take_slot(9, 120, 470);
	CHECK(slots.taken_count(130) == 2 && slots.can_ask(7, 130) && slots.can_ask(9, 130) && !slots.can_ask(11, 130));
	CHECK(!slots.can_ask(11, 449) && slots.can_ask(11, 450) && slots.taken_count(450) == 1 &&
		slots.can_ask(9, 450));
	slots.take_slot(9, 460, 810);  // asked again: the slot lasts from this ask
	slots.take_slot(11, 460, 810);
	CHECK(slots.taken_count(470) == 2 && !slots.can_ask(7, 470) && !slots.can_ask(7, 809) &&
		slots.can_ask(7, 810) && slots.taken_count(810) == 0);
}

// How long a node keeps its slot after its last ask, on the default link: 24 ms for the ask to arrive, 4 x 73 ms until
// an ask that is not repeated expires, 24 ms for the last piece to arrive, and 8 ms for late wakeups.
TEST(provider_slots_expire_a_fixed_time_after_the_last_ask)
{
	const Timing timing;
	const Link link;
	CHECK(timing.ask_expires_after(link) == ms_to_ns(292) &&
			timing.provider_slot_expires_after(link) == ms_to_ns(348),
		std::format("{} and {}", timing.ask_expires_after(link), timing.provider_slot_expires_after(link)));
}

// The values asked from each node at a priority no step waits for are counted over all fetch tables. A fetch that ends,
// or a table that is destroyed, takes its counts with it.
TEST(provider_slots_count_the_values_asked_from_each_node)
{
	ProviderSlots slots(5);
	const auto range = [](int32_t index) {
		return MissingValue{ .name = weights_name(1, index), .priority = Priority::background };
	};
	FetchTable table(&slots);
	table.replace_all({ range(0), range(1), MissingValue{ weights_name(1, 2) } });
	ask_node(table, *table.find(weights_name(1, 0)), 3, 1);
	ask_node(table, *table.find(weights_name(1, 1)), 3, 1);
	ask_node(table, *table.find(weights_name(1, 2)), 3, 1);
	{
		FetchTable other_table(&slots);
		other_table.replace_all({ with_priority(Priority::extra_copy, weights_name(1, 7)) });
		ask_node(other_table, *other_table.find(weights_name(1, 7)), 4, 1);
		CHECK(slots.asked_counts() == (std::map<int32_t, int>{ { 3, 2 }, { 4, 1 } }));
	}
	CHECK(slots.asked_counts() == (std::map<int32_t, int>{ { 3, 2 } }));
	ask_node(table, *table.find(weights_name(1, 1)), 4, 1);
	CHECK(slots.asked_counts() == (std::map<int32_t, int>{ { 3, 1 }, { 4, 1 } }));
	table.replace_all(std::vector<MissingValue>{ range(1) });
	CHECK(slots.asked_counts() == (std::map<int32_t, int>{ { 4, 1 } }));
}
