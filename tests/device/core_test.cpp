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

#include "tests/runtime/harness.h"
#include "device/clock.h"
#include "gguf.h"
#include "runtime/node/budget.h"
#include "model/model.h"
#include "protocol/reduce.h"
#include "protocol/relay.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/net.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/node/disk_storage.h"
#include "runtime/node/fetch.h"
#include "runtime/node/rows.h"
#include "runtime/run_plan.h"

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
	c.low_from(0);
	CHECK(c.high(100, 10) == 110 && c.high(105, 10) == 120);	// behind the first; touching it
	CHECK(c.high(200, 5) == 205 && c.free_at() == 205);
	CHECK(c.high(150, 0) == 205 && c.free_at() == 205 && c.idle(90, 210) == 95);	// nothing charged
	CHECK(c.low_end(90, 50) == 160 && c.low_end(90, 100) == 215 && c.low_end(130, 10) == 140 && c.low_end(110, 5) == 125);
	CHECK(c.idle(90, 210) == 95 && c.idle(110, 115) == 0 && c.idle(120, 200) == 80);
	c.low_from(150);
	CHECK(c.high(300, 1) == 301 && c.idle(100, 120) == 20 && c.idle(200, 205) == 0);	// [100, 120) forgotten: idle, as asked now
	c.low_none();
	CHECK(c.high(400, 1) == 401 && c.idle(200, 205) == 5 && c.idle(300, 301) == 1 && c.idle(400, 401) == 0);
}
