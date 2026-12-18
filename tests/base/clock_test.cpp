// Tests of a dilated run's clock (base/clock.h).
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
#include "base/clock.h"
#include "base/util.h"
#include "gguf.h"
#include "layout/node_budget.h"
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

using namespace base;
using namespace model;
using namespace protocol;
using namespace runtime;

// A dilated run's clock (base/clock.h, RunClock), d = 2: the device's runs half as fast as the host's from the run's
// origin; a wait of the device's time takes twice as long on the host, a sleep and the loop's alike; the plan's
// dilation line needs log_t0
void test_dilated_clock()
{
	struct Undilate {
		~Undilate() { dilate(0, 1); }
	} undo;
	const uint64_t h0 = host_ns();
	dilate(h0, 2);
	CHECK(device_at(h0) == h0 && host_at(h0 + 1000000) == h0 + 2000000 && device_at(h0 + 2000000) == h0 + 1000000);
	CHECK(host_span(10000000) == 20000000 && device_span(20000000) == 10000000);
	CHECK(host_ms(200) == 400 && host_ms(-1) == -1 && host_ms(0) == 0);
	uint64_t s0 = host_ns(), d0 = now_ns();
	sleep_ns(20000000);	// the device's 20 ms: the host's 40
	CHECK(host_ns() - s0 >= 40000000 && now_ns() - d0 >= 20000000 && host_ns() - s0 < 1000000000);
	Loop loop;
	const int pa = free_port();
	const RunPlan plan = plan_of({ pa });
	Endpoint a(plan, 0, LO, pa, loop, [](Msg &&) {});
	a.start();
	uint64_t woke = 0;
	a.on_wake = [&] {
		woke = host_ns();
		loop.stop();
	};
	s0 = host_ns();
	d0 = now_ns();
	a.wake_at(d0 + 20000000);
	loop.run(10000000000ULL, [] {});
	CHECK(woke >= s0 + 40000000 && woke < s0 + 1000000000);
	dilate(0, 1);
	const std::string p = plan_with("log_t0 5\ndilation 2\n");
	const RunPlan r = read_plan(p);
	unlink(p.c_str());
	CHECK(r.dilation == 2 && r.log_t0 == 5);
	CHECK(plan_refused(plan_with("dilation 2\n")));		// no origin
	CHECK(plan_refused(plan_with("log_t0 5\ndilation 0.5\n")));
	CHECK(!plan_refused(plan_with("dilation 1\n")));
}
