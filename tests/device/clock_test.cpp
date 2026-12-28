// Tests of a slowed-down run's clock (device/clock.h).
#include "device/clock.h"

#include <cstdint>

#include "runtime/loop.h"
#include "tests/check.h"
#include "tests/runtime/harness.h"

using namespace device;
using namespace runtime;

namespace {

// The clock at this slowdown from now on, until the end of the test.
struct SlowedClock {
	explicit SlowedClock(double slowdown)
		: origin_ns(host_ns())
	{
		slow_down(origin_ns, slowdown);
	}
	~SlowedClock() { slow_down(0, 1); }
	const uint64_t origin_ns;
};

constexpr uint64_t ms = 1000000;

}  // namespace

// The two clocks agree at the origin, and before it one lags as it does after it.
TEST(clock_of_a_run_at_half_speed_takes_two_of_the_hosts_ns_for_one)
{
	const SlowedClock clock(2);
	const uint64_t origin = clock.origin_ns;
	CHECK(device_at(origin) == origin && host_at(origin) == origin);
	CHECK(host_at(origin + ms) == origin + 2 * ms && device_at(origin + 2 * ms) == origin + ms);
	CHECK(host_at(origin - ms) == origin - 2 * ms && device_at(origin - 2 * ms) == origin - ms);
	CHECK(host_span(10 * ms) == 20 * ms && host_span(-10 * (int64_t)ms) == -20 * (int64_t)ms);
}

// Exact also for a time that a double does not hold to the ns.
TEST(clock_of_a_run_at_full_speed_is_the_hosts)
{
	const uint64_t time = (1ull << 60) + 1;
	CHECK(device_at(time) == time && host_at(time) == time && host_span((int64_t)time) == (int64_t)time);
}

TEST(clock_makes_a_sleep_and_a_loops_wait_as_long_as_the_device_would)
{
	const SlowedClock clock(2);
	uint64_t host_began = host_ns(), device_began = device_ns();
	sleep_ns(20 * ms);
	CHECK(host_ns() - host_began >= 40 * ms && device_ns() - device_began >= 20 * ms);
	Loop loop;
	uint64_t woke_at = 0;  // the host's time
	host_began = host_ns();
	device_began = device_ns();
	loop.at(device_began + 20 * ms, [&] {
		woke_at = host_ns();
		loop.stop();
	});
	CHECK(run_to_stop(loop) && woke_at >= host_began + 40 * ms);
}
