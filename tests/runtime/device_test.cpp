// Tests of a device on the host, its core on a node's endpoint (runtime/device.h).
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

// The device's core (device.h) on a node's endpoint: a datagram is read only once the core has done what the one
// before it charged (in), and an event of the protocol that came meanwhile waits for it too, before the next datagram;
// what a node sends leaves once its core has sent it (out), held until release_early before then, in order
TEST(core_gate)
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	const RunPlan plan = plan_of({ pa, pb });
	std::vector<uint64_t> at;
	std::vector<int> order;
	HostDevice ca(loop, CoreCosts{ 0, 2000000, 0 }), cb(loop, CoreCosts{ 3000000, 0, 0 });
	Endpoint a(plan, at_of(plan, 0), loop, ca, test_bufs(plan));
	Endpoint b(plan, at_of(plan, 1), loop, cb, test_bufs(plan));
	a.start([](int, std::vector<char> &&) {});
	b.start([&](int, std::vector<char> &&bytes) {  // at the core's time of the event: what the core charged,
						       // however late the loop is
		at.push_back(cb.time());
		for (int k = 0; k < 4; k++)
			if (intact(bytes, k, 10))
				order.push_back(k);
	});
	const uint64_t t0 = device_ns();
	for (int k = 0; k < 4; k++)
		a.way_out().send(1, numbered(k, 10));
	CHECK(ca.counts.core_out == 4 && ca.counts.core_held == 4 && ca.free_at() >= t0 + 8000000);
	uint64_t ran = 0;
	bool asked = false;
	CHECK(run_until(loop, 2, [&] {
		if (at.size() == 1 && !asked) {
			asked = true;
			cb.run([&] { ran = cb.time(); });
		}
		return at.size() == 4 && ran;
	}));
	CHECK(order == std::vector<int>({ 0, 1, 2, 3 }) && cb.counts.core_in == 4);
	CHECK(at[0] >= t0 + 1500000);  // its first datagram's out, less release_early
	for (size_t k = 1; k < at.size(); k++)
		CHECK(at[k] - at[k - 1] >= 3000000);    // in: each after the one before was charged
	CHECK(ran >= at[0] + 3000000 && ran <= at[1]);  // the event before the next datagram
}

// The core's own time (device.h): datagrams that wait for it are each at the time the one before freed it, to the
// ns, however late the loop gets to them; what an event sends is charged from the event's time on; the first at its
// stamp, when it came, not when the loop read it
TEST(core_time)
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	const RunPlan plan = plan_of({ pa, pb });
	HostDevice cb(loop, CoreCosts{ 1000000, 500000, 0 });
	std::vector<uint64_t> t, read;
	uint64_t free_after_send = 0;
	HostDevice ca(loop, CoreCosts{});  // charges nothing: all six come at once
	Endpoint a(plan, at_of(plan, 0), loop, ca, test_bufs(plan));
	Endpoint b(plan, at_of(plan, 1), loop, cb, test_bufs(plan));
	a.start([](int, std::vector<char> &&) {});
	b.start([&](int, std::vector<char> &&) {
		t.push_back(cb.time());
		read.push_back(device_ns());
		if (t.size() == 3) {
			b.way_out().send(0, numbered(9, 10));
			free_after_send = cb.free_at();
		}
	});
	const uint64_t t0 = device_ns();
	for (int k = 0; k < 6; k++)
		a.way_out().send(1, numbered(k, 10));
	CHECK(run_until(loop, 2, [&] { return t.size() == 6; }));
	CHECK(t[0] >= t0 && t[0] <= read[0]);
	for (size_t k = 1; k < t.size(); k++)
		CHECK(t[k] - t[k - 1] ==
			(k == 3 ? 1500000u : 1000000u));  // in; after the third, its datagram's out too
	CHECK(free_after_send == t[2] + 1500000);
	CHECK(cb.counts.core_in == 6 && cb.counts.core_out == 1);
}

// The protocol's own work (device.h): charged by the instructions the loop's thread retires in each event, at the
// device's instruction_ps: what the event did before a datagram it sends goes on the core before the datagram's out,
// the rest once the event is over
TEST(core_work)
{
	CHECK(thread_counters().counts_instructions());
	Loop loop;
	HostDevice c(loop, CoreCosts{ 0, 1000000, 2000, 0 });  // 2 ns an instruction, 1 ms a datagram out
	auto retire = [](uint64_t n) {  // this thread retiring n instructions (and up to some thousands more)
		volatile uint64_t x = 0;
		const uint64_t end = thread_instructions() + n;
		while (thread_instructions() < end)
			for (int i = 0; i < 1000; i++)
				x = x + i;
	};
	uint64_t start = 0, sent = 0, before = 0, work_at_send = 0;
	c.run([&] {
		start = c.time();
		retire(1000000);
		before = c.counts.core_work_ns;  // nothing charged yet
		sent = c.sent();
		work_at_send = c.counts.core_work_ns;
		retire(500000);
	});
	CHECK(before == 0 && work_at_send >= 2000000 && work_at_send < 2200000);
	CHECK(sent == start + work_at_send + 1000000);  // the work before it, then its out
	const uint64_t rest = c.counts.core_work_ns - work_at_send;
	CHECK(rest >= 1000000 && rest < 1100000 && c.free_at() == sent + rest);  // the rest, at the event's end
	CHECK(c.counts.core_work_ns == 2 * c.counts.core_instructions && c.counts.core_out == 1);
}

// The loop behind the core (HostDevice::left_late): each datagram late by its own span, the time behind their union. A
// burst that left late together counts its span once; a span apart from the one before counts whole; one that
// begins inside the counted time counts only what is past it
TEST(core_behind)
{
	Loop loop;
	HostDevice c(loop, CoreCosts{ 1000, 1000, 0 });
	for (int k = 0; k < 5; k++)  // sent at 100..104, all left at 200
		c.left_late(100 + k, 200);
	CHECK(c.counts.core_late == 5 && c.counts.core_late_ns == 100 + 99 + 98 + 97 + 96);
	CHECK(c.counts.core_behind_ns == 100);
	c.left_late(300, 310);  // apart: whole
	CHECK(c.counts.core_behind_ns == 110);
	c.left_late(305, 330);  // from inside what is counted: only 310..330
	CHECK(c.counts.core_behind_ns == 130);
	c.left_late(320, 330);  // within it: nothing more
	CHECK(c.counts.core_behind_ns == 130 && c.counts.core_late == 8);
}
