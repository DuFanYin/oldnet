// Tests of the device's core's time (device/core.h).
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "device/clock.h"
#include "gguf.h"
#include "model/model.h"
#include "protocol/base/reduce.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/net.h"
#include "runtime/node/budget.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/node/disk_storage.h"
#include "runtime/run_plan.h"
#include "tests/runtime/harness.h"

using namespace device;
using namespace model;
using namespace protocol;
using namespace runtime;

// the device's core's time (device/core.h): high work first come, first served, touching spans one; low work only where
// none runs; what low work would have had of a time; the spans that ended before the low work's start, or before the
// time charged when none runs, forgotten
TEST(core_timeline)
{
	CoreTimeline c;
	c.begin_low_work(0);
	CHECK(c.add_high_work(100, 10) == 110 && c.add_high_work(105, 10) == 120);  // behind the first; touching it
	CHECK(c.add_high_work(200, 5) == 205 && c.free_at() == 205);
	CHECK(c.add_high_work(150, 0) == 205 && c.free_at() == 205 && c.idle(90, 210) == 95);  // nothing charged
	CHECK(c.low_work_end(90, 50) == 160 && c.low_work_end(90, 100) == 215 && c.low_work_end(130, 10) == 140 &&
		c.low_work_end(110, 5) == 125);
	CHECK(c.idle(90, 210) == 95 && c.idle(110, 115) == 0 && c.idle(120, 200) == 80);
	c.begin_low_work(150);
	CHECK(c.add_high_work(300, 1) == 301 && c.idle(100, 120) == 20 &&
		c.idle(200, 205) == 0);  // [100, 120) forgotten: idle, as asked now
	c.end_low_work();
	CHECK(c.add_high_work(400, 1) == 401 && c.idle(200, 205) == 5 && c.idle(300, 301) == 1 &&
		c.idle(400, 401) == 0);
}
