// Tests of the time of the device's one core (device/core.h).
#include "device/core.h"

#include "tests/check.h"

using namespace device;

// Work that comes while the core is busy starts as the work before it ends.
TEST(core_timeline_does_high_work_first_come_first_served)
{
	CoreTimeline core;
	core.begin_low_work(0);
	CHECK(core.add_high_work(100, 10) == 110 && core.add_high_work(105, 10) == 120);
	CHECK(core.add_high_work(200, 5) == 205 && core.free_at() == 205);
}

TEST(core_timeline_charges_no_time_for_work_of_none)
{
	CoreTimeline core;
	core.begin_low_work(0);
	core.add_high_work(200, 5);
	CHECK(core.add_high_work(150, 0) == 205 && core.add_high_work(300, 0) == 300);
	CHECK(core.free_at() == 205 && core.idle_ns(90, 210) == 115);
}

// The core is busy with high work in [100, 120) and [200, 205).
TEST(core_timeline_does_low_work_where_no_high_work_runs)
{
	CoreTimeline core;
	core.begin_low_work(0);
	core.add_high_work(100, 10);
	core.add_high_work(105, 10);
	core.add_high_work(200, 5);
	CHECK(core.low_work_ends_at(90, 5) == 95 && core.low_work_ends_at(130, 10) == 140);
	CHECK(core.low_work_ends_at(90, 50) == 160 && core.low_work_ends_at(110, 5) == 125);
	CHECK(core.low_work_ends_at(90, 100) == 215);
	CHECK(core.idle_ns(90, 210) == 95 && core.idle_ns(120, 200) == 80);
	CHECK(core.idle_ns(110, 115) == 0 && core.idle_ns(110, 110) == 0);
}

// High work that ended before is forgotten, so a time in it reads as idle. High work after it is kept.
TEST(core_timeline_keeps_high_work_only_from_where_low_work_runs)
{
	CoreTimeline core;
	core.begin_low_work(0);
	core.add_high_work(100, 20);
	core.add_high_work(200, 5);
	core.begin_low_work(150);
	CHECK(core.add_high_work(300, 1) == 301);
	CHECK(core.idle_ns(100, 120) == 20 && core.idle_ns(200, 205) == 0);
	core.end_low_work();  // then only what a new work may touch is kept
	CHECK(core.add_high_work(400, 1) == 401);
	CHECK(core.idle_ns(200, 205) == 5 && core.idle_ns(300, 301) == 1 && core.idle_ns(400, 401) == 0);
}

// 1500 ps an instruction. A message taken in is a datagram and the protocol's average work on it.
TEST(core_costs_are_charged_only_where_a_device_gives_one)
{
	const CoreCosts costs{
		.datagram_in_ns = 100, .datagram_out_ns = 50, .instruction_ps = 1500, .message_instructions = 1000
	};
	CHECK(costs.is_charged() && costs.ns_of(3) == 4 && costs.message_in_ns() == 100 + 1500);
	CHECK(!CoreCosts{}.is_charged() && !CoreCosts{ .message_instructions = 1000 }.is_charged());
	CHECK(CoreCosts{ .datagram_out_ns = 1 }.is_charged() && CoreCosts{ .instruction_ps = 1 }.is_charged());
}
