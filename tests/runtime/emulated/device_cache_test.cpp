// Tests of the device's memory as an op sees it (runtime/emulated/device_cache.h): the roofline, the cache.
#include "runtime/emulated/device_cache.h"

#include "tests/check.h"

using namespace runtime;

// One rule for every op: on the device it takes as long as its slowest resource, its compute or its memory
// (the bytes it reads from it at the device's bandwidth), and the overhead of running an op alone; never
// their sum
TEST(an_op_takes_as_long_as_its_slowest_resource)
{
	CHECK(roofline(22400000, 0, 8000000, 0.4) == 22400000);          // compute: 22.4 > 20 ms
	CHECK(roofline(22400000, 0, 16000000, 0.4) == 40000000);         // memory: 40 > 22.4 ms
	CHECK(roofline(20160000, 100000, 0, 0.4) == 100000 + 20160000);  // and the overhead
	CHECK(roofline(20160000, 100000, 4000000, 0.4) == 100000 + 20160000);
	CHECK(roofline(20160000, 100000, 9000000, 0.4) == 100000 + 22500000);
	CHECK(roofline(0, 100, 0, 0.4) == 100);                // an op of no work
	CHECK(roofline(22400000, 0, 8000000, 0) == 22400000);  // no memory modelled
}

// The device's cache holds the address ranges the ops touched, the least recently used out first; what is
// in it is not read from memory again; a range larger than it streams through and leaves nothing
TEST(device_cache_holds_what_was_touched_last)
{
	DeviceCache c;
	c.cap = 1000;
	CHECK(c.touch(0, 400) == 400 && c.touch(0, 400) == 0);      // the second time, in it
	CHECK(c.touch(100, 200) == 0 && c.touch(300, 500) == 100);  // a part of it; partly
	CHECK(c.touch(1000, 1600) == 600);                          // [0, 500) out: least recently used
	CHECK(c.touch(0, 100) == 100);
	CHECK(c.touch(1000, 1600) == 0);
	CHECK(c.touch(5000, 6001) == 1001);  // larger than the cache: streamed, nothing left
	CHECK(c.touch(1000, 1600) == 600);
	c.fill(500);  // bytes of work outside a graph
	CHECK(c.touch(1000, 1600) == 600);
	c.touch(0, 300);
	c.fill(500);  // room made: the least recent out
	CHECK(c.touch(0, 300) == 0 && c.touch(1000, 1600) == 600);
	c.clear();
	CHECK(c.touch(0, 300) == 300);
}
