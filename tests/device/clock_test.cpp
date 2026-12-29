// Tests of a slowed-down run's clock (device/clock.h).
#include "device/clock.h"

#include <cstdint>

#include "runtime/loop.h"
#include "tests/check.h"
#include "tests/runtime/harness.h"

using namespace device;
using namespace runtime;

namespace {

// The device's clock goes so many times slower than the host's until the end of the test.
struct DilatedClock {
	explicit DilatedClock(double dilation)
		: origin_ns(host_ns())
	{
		set_run_clock(origin_ns, dilation);
	}
	~DilatedClock() { set_run_clock(0, 1); }
	const uint64_t origin_ns;
};

constexpr int64_t ms = 1000000;

}  // namespace

TEST(clock_takes_the_kernels_times_in_ns)
{
	CHECK_EQ(to_ns(timespec{ .tv_sec = 2, .tv_nsec = 5 }), 2'000'000'005u);
	CHECK_EQ(to_ns(timeval{ .tv_sec = 2, .tv_usec = 5 }), 2'000'005'000u);
}

// The two clocks agree at the origin, and before it one lags as it does after it.
TEST(clock_of_a_run_at_half_speed_takes_two_of_the_hosts_ns_for_one)
{
	const DilatedClock clock(2);
	const uint64_t origin = clock.origin_ns;
	CHECK(device_at(origin) == origin && host_at(origin) == origin);
	CHECK(host_at(origin + ms) == origin + 2 * ms && device_at(origin + 2 * ms) == origin + ms);
	CHECK(host_at(origin - ms) == origin - 2 * ms && device_at(origin - 2 * ms) == origin - ms);
	CHECK(host_duration(10 * ms) == 20 * ms && host_duration(-10 * ms) == -20 * ms);
}

// Also for a time that a double does not hold to the ns.
TEST(clock_of_a_run_at_full_speed_is_the_hosts)
{
	constexpr int64_t duration = (int64_t{ 1 } << 60) + 1;
	constexpr uint64_t time = duration;
	CHECK(device_at(time) == time && host_at(time) == time && host_duration(duration) == duration);
}

TEST(clock_makes_a_sleep_and_a_loops_wait_as_long_as_the_device_would)
{
	const DilatedClock clock(2);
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
