// Tests of the device's memory as an op sees it (runtime/emulated/device_cache.h): the roofline, the cache.
#include "runtime/emulated/device_cache.h"

#include "tests/check.h"

using namespace runtime;

// Its compute or its memory, never their sum. What running an op alone takes comes on top.
TEST(roofline_is_the_time_of_the_slowest_resource)
{
	const auto total_ns = [](uint64_t compute_ns, uint64_t single_op_ns, uint64_t cold_bytes, double memory_gbs) {
		return roofline(compute_ns, single_op_ns, cold_bytes, memory_gbs).total_ns;
	};
	CHECK(total_ns(22400000, 0, 8000000, 0.4) == 22400000);          // compute: 22.4 > 20 ms
	CHECK(total_ns(22400000, 0, 16000000, 0.4) == 40000000);         // memory: 40 > 22.4 ms
	CHECK(total_ns(20160000, 100000, 0, 0.4) == 100000 + 20160000);  // and the overhead
	CHECK(total_ns(20160000, 100000, 4000000, 0.4) == 100000 + 20160000);
	CHECK(total_ns(20160000, 100000, 9000000, 0.4) == 100000 + 22500000);
	CHECK(total_ns(0, 100, 0, 0.4) == 100);                // an op of no work
	CHECK(total_ns(22400000, 0, 8000000, 0) == 22400000);  // no memory modelled
	CHECK(roofline(22400000, 100000, 8000000, 0.4).memory_ns == 20000000);
	CHECK(roofline(22400000, 100000, 8000000, 0).memory_ns == 0);
}

// What is in it is not read from the memory again. A range larger than it streams through and leaves nothing.
TEST(device_cache_holds_what_was_touched_last)
{
	DeviceCache cache;
	cache.max_bytes = 1000;
	CHECK(cache.touch(0, 400) == 400 && cache.touch(0, 400) == 0);      // the second time, in it
	CHECK(cache.touch(100, 200) == 0 && cache.touch(300, 500) == 100);  // a part of it; partly
	CHECK(cache.touch(1000, 1600) == 600);                              // [0, 500) out: least recently used
	CHECK(cache.touch(0, 100) == 100);
	CHECK(cache.touch(1000, 1600) == 0);
	CHECK(cache.touch(5000, 6001) == 1001);  // larger than the cache: streamed, nothing left
	CHECK(cache.touch(1000, 1600) == 600);
	cache.fill(500);  // bytes of work outside a graph
	CHECK(cache.touch(1000, 1600) == 600);
	(void)cache.touch(0, 300);
	cache.fill(500);  // room made: the least recent out
	CHECK(cache.touch(0, 300) == 0 && cache.touch(1000, 1600) == 600);
	cache.clear();
	CHECK(cache.touch(0, 300) == 300);
}
