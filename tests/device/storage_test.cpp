// Tests of the device's storage's time (device/storage.h, device/shared_device.h).
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

#include "tests/runtime/harness.h"
#include "device/clock.h"
#include "device/shared_device.h"
#include "device/storage.h"

using namespace device;

// the storage's time: a request in the first gap from when it may start that holds it, touching spans one, a later
// call at an earlier time before the rest; a read or write cut into pieces back to back, each in its gap; what ended
// before a time forgotten. A request of no time takes nothing: inside a span it ends where the span does, in a gap or
// at a span's start where it starts
TEST(storage_timeline)
{
	StorageTimeline s;
	CHECK(s.reserve(100, 10) == 110 && s.reserve(100, 10) == 120 && s.reserve(101, 0) == 120);	// behind the first; touching it
	CHECK(s.reserve(200, 10) == 210);
	CHECK(s.reserve(120, 50) == 170 && s.reserve(101, 0) == 170 && s.reserve(170, 0) == 170);	// [100, 170) [200, 210)
	CHECK(s.reserve(150, 40) == 250 && s.reserve(201, 0) == 250);	// the gap [170, 200) too short: [100, 170) [200, 250)
	CHECK(s.reserve(150, 30) == 200 && s.reserve(101, 0) == 250);	// fills it: [100, 250)
	CHECK(s.reserve(50, 20) == 70 && s.reserve(51, 0) == 70 && s.reserve(70, 0) == 70);	// an earlier time: [50, 70) [100, 250)
	CHECK(s.reserve(60, 40) == 290 && s.reserve(101, 0) == 290);	// [70, 100) too short: [50, 70) [100, 290)
	CHECK(s.reserve(0, 0) == 0);		// nothing
	CHECK(s.reserve_pieces(60, 75, 30) == 335 && s.reserve(51, 0) == 335);	// [70, 100), [290, 320), [320, 335): [50, 335)
	s.forget(300);
	CHECK(s.reserve(300, 0) == 335);	// [50, 335) ends after 300: kept
	s.forget(335);
	CHECK(s.reserve(10, 5) == 15);
}

// a device's storage shared by threads (device/shared_device.h): what they wait for together takes as long as all
// of it, one after the other; a short request waits at most a piece of a long one; a thread's time ahead of the clock
// leaves the gap before it to the others; a read stopped meanwhile stops
TEST(storage_shared)
{
	const uint64_t ms = 1000000;
	// 2 ms a piece (512 KiB at 262.144 MB/s), no latency
	const StorageSpec spec = { (double)storage_request / 2e3, 0 };
	auto bytes = [&](uint64_t ns) { return (uint64_t)((double)ns / 1e9 * spec.mbs * 1e6); };
	{	// four threads, 20 ms each
		SharedDevice d(CoreCosts{}, spec);
		std::atomic<uint64_t> last{ 0 };
		const uint64_t t0 = device_ns();
		std::vector<std::thread> ts;
		for (int i = 0; i < 4; i++)
			ts.emplace_back([&] {
				d.storage_wait(0, bytes(20 * ms), 0);
				const uint64_t t = device_ns();
				uint64_t was = last.load();
				while (t > was && !last.compare_exchange_weak(was, t)) {
				}
			});
		for (auto &t : ts)
			t.join();
		CHECK(last - t0 >= 79 * ms && last - t0 < 160 * ms);
		CHECK(d.storage_counts().pieces >= 40 && d.storage_counts().pieces <= 44 && d.storage_counts().waited_ns >= 100 * ms);
	}
	{	// 40 ms, and 0.4 ms asked 5 ms after it began: done before the long one, after at most a piece
		SharedDevice d(CoreCosts{}, spec);
		uint64_t long_end = 0;
		std::thread a([&] {
			d.storage_wait(0, bytes(40 * ms), 0);
			long_end = device_ns();
		});
		sleep_ns(5 * ms);
		const uint64_t t = device_ns();
		d.storage_wait(0, bytes(ms * 4 / 10), 0);
		const uint64_t short_end = device_ns();
		a.join();
		CHECK(short_end - t < 2 * ms + ms * 4 / 10 + 10 * ms && short_end < long_end);
	}
	{	// a read 50 ms ahead of the clock (a compute's padding), then one now: the one now is not behind it
		SharedDevice d(CoreCosts{}, spec);
		const uint64_t now = device_ns();
		CHECK(d.storage_reserve(now + 50 * ms, 10 * ms) == now + 60 * ms);
		d.storage_wait(0, bytes(5 * ms), 0);
		CHECK(device_ns() - now < 30 * ms);
	}
	{	// stopped after the first piece
		SharedDevice d(CoreCosts{}, spec);
		int pieces = 0;
		CHECK(!d.storage_wait(0, bytes(20 * ms), 0, [&](uint64_t until) { return ++pieces < 2 && SharedDevice::sleep_until(until); }));
		CHECK(pieces == 2);
	}
	{	// the host's own time counts first; no storage: nothing to wait for
		SharedDevice d(CoreCosts{}, spec);
		const uint64_t t = device_ns();
		CHECK(d.storage_wait(0, bytes(10 * ms), 9 * ms) && device_ns() - t < 6 * ms && d.storage_counts().pieces == 1);
		SharedDevice none(CoreCosts{}, StorageSpec{});
		CHECK(none.storage_wait(1, 1 << 30, 0) && none.storage_counts().pieces == 0);
	}
}
