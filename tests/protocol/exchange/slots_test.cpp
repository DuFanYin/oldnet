// Tests of the slots of a node's link down (protocol/exchange/slots.h): no more nodes are asked at once than there are
// slots, and a node keeps its slot until the time after its last ask by which nothing more of it comes.
#include <cstdint>
#include <format>

#include "protocol/base/settings.h"
#include "protocol/exchange/slots.h"
#include "tests/check.h"

using namespace protocol;

// Two slots: two nodes asked take them, and a third may not be asked while either may still give; each of the two may
// be asked on. A slot is free when its node was last asked that long ago, and not a moment sooner; asked again, it is
// kept from then
TEST(slots_are_taken_by_who_is_asked_and_free_by_time)
{
	Slots s(2);
	CHECK(s.may(7, 100) && s.taken(100) == 0);
	s.asked(7, 100, 450);
	s.asked(9, 120, 470);
	CHECK(s.taken(130) == 2 && s.may(7, 130) && s.may(9, 130) && !s.may(11, 130));
	CHECK(!s.may(11, 449) && s.may(11, 450) && s.taken(450) == 1 && s.may(9, 450));
	s.asked(9, 460, 810);	// (asked on: its slot is kept from the last ask)
	s.asked(11, 460, 810);
	CHECK(s.taken(470) == 2 && !s.may(7, 470) && !s.may(7, 809) && s.may(7, 810) && s.taken(810) == 0);
}

// How long a node keeps its slot after it was last asked, on the link every node has: the ask's trip, 24 ms; the four
// periods of 73 ms that its ask lasts unrepeated; its last piece's trip; and 8 ms for the wakeups that come late
TEST(slot_is_void_a_time_after_the_last_ask)
{
	const Timing times;
	const Link link;
	CHECK(times.said_still(link) == ms_ns(292) && times.slot_void(link) == ms_ns(348), std::format("{} and {}", times.said_still(link), times.slot_void(link)));
}
