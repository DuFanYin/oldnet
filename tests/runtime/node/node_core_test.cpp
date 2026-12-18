// Tests of the device's core on a node's endpoint (runtime/node/node_core.h).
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

// The device's core (node_core.h) on a node's endpoint: a datagram is read only once the core has done what the one
// before it charged (in), and an event of the protocol that came meanwhile waits for it too, before the next datagram;
// what a node sends leaves once its core has sent it (out), held until RELEASE_EARLY before then, in order
void test_core_gate()
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	const RunPlan plan = plan_of({ pa, pb });
	std::vector<uint64_t> at;
	std::vector<int> order;
	Endpoint a(plan, 0, LO, pa, loop, [](Msg &&) {});
	Endpoint b(plan, 1, LO, pb, loop, [&](Msg &&m) {
		at.push_back(now_ns());
		order.push_back((int)m.h.req_id);
	});
	NodeCore ca(loop, CoreCosts{ 0, 2000000, 0 }), cb(loop, CoreCosts{ 3000000, 0, 0 });
	a.core = &ca;
	b.core = &cb;
	a.start();
	b.start();
	const uint64_t t0 = now_ns();
	for (int k = 0; k < 4; k++)
		a.datagram(1, numbered(k, 10));
	CHECK(ca.counts.core_out == 4 && ca.counts.core_held == 4 && ca.free_at() >= t0 + 8000000);
	uint64_t ran = 0;
	bool asked = false;
	CHECK(run_until(loop, 2, [&] {
		if (at.size() == 1 && !asked) {
			asked = true;
			cb.run([&] { ran = now_ns(); });
		}
		return at.size() == 4 && ran;
	}));
	CHECK(order == std::vector<int>({ 0, 1, 2, 3 }) && cb.counts.core_in == 4);
	CHECK(at[0] >= t0 + 1500000);			// its first datagram's out, less RELEASE_EARLY
	for (size_t k = 1; k < at.size(); k++)
		CHECK(at[k] - at[k - 1] >= 2900000);	// in, less the time from its charge to the protocol
	CHECK(ran >= at[0] + 2900000 && ran <= at[1]);	// the event before the next datagram
}

// The core's own time (node_core.h): datagrams that wait for it are each at the time the one before freed it, to the
// ns, however late the loop gets to them; what an event sends is charged from the event's time on; the first at its
// stamp, when it came, not when the loop read it
void test_core_time()
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	const RunPlan plan = plan_of({ pa, pb });
	NodeCore cb(loop, CoreCosts{ 1000000, 500000, 0 });
	std::vector<uint64_t> t, read;
	uint64_t free_after_send = 0;
	Endpoint *bp = nullptr;
	Endpoint a(plan, 0, LO, pa, loop, [](Msg &&) {});
	Endpoint b(plan, 1, LO, pb, loop, [&](Msg &&) {
		t.push_back(cb.time());
		read.push_back(now_ns());
		if (t.size() == 3) {
			bp->datagram(0, numbered(9, 10));
			free_after_send = cb.free_at();
		}
	});
	bp = &b;
	b.core = &cb;
	a.start();
	b.start();
	const uint64_t t0 = now_ns();
	for (int k = 0; k < 6; k++)	// a charges nothing: all six come at once
		a.datagram(1, numbered(k, 10));
	CHECK(run_until(loop, 2, [&] { return t.size() == 6; }));
	CHECK(t[0] >= t0 && t[0] <= read[0]);
	for (size_t k = 1; k < t.size(); k++)
		CHECK(t[k] - t[k - 1] == (k == 3 ? 1500000u : 1000000u));	// in; after the third, its datagram's out too
	CHECK(free_after_send == t[2] + 1500000);
	CHECK(cb.counts.core_in == 6 && cb.counts.core_out == 1);
}

// The loop behind the core (NodeCore::left_late): each datagram late by its own span, the time behind their union. A
// burst that left late together counts its span once; a span apart from the one before counts whole; one that
// begins inside the counted time counts only what is past it
void test_core_behind()
{
	Loop loop;
	NodeCore c(loop, CoreCosts{ 1000, 1000, 0 });
	for (int k = 0; k < 5; k++)		// sent at 100..104, all left at 200
		c.left_late(100 + k, 200);
	CHECK(c.counts.core_late == 5 && c.counts.core_late_ns == 100 + 99 + 98 + 97 + 96);
	CHECK(c.counts.core_behind_ns == 100);
	c.left_late(300, 310);			// apart: whole
	CHECK(c.counts.core_behind_ns == 110);
	c.left_late(305, 330);			// from inside what is counted: only 310..330
	CHECK(c.counts.core_behind_ns == 130);
	c.left_late(320, 330);			// within it: nothing more
	CHECK(c.counts.core_behind_ns == 130 && c.counts.core_late == 8);
}
