// Tests of the small device's core as a node's loop charges it (runtime/emulated/core.h).
#include "runtime/emulated/core.h"

#include <cstdint>
#include <string>
#include <vector>

#include "device/clock.h"
#include "runtime/emulated/network.h"
#include "runtime/endpoint.h"
#include "runtime/event_gate.h"
#include "tests/runtime/emulated/harness.h"
#include "tests/runtime/harness.h"

using namespace device;

constexpr uint64_t ms = 1000000;

// A datagram is read once the core has done what the one before it was charged. An event that came meanwhile waits for
// that too, and runs before the next datagram.
TEST(core_runs_an_event_once_what_was_charged_before_it_is_done)
{
	Loop loop;
	const RunPlan plan = plan_of({ free_port(), free_port() });
	EventGate at_once(loop);
	EmulatedCore core(loop, CoreCosts{ .in = 3 * ms });
	Endpoint sender(plan, 0, plan.node_addresses[0], loop, at_once, test_buffers(plan));
	Endpoint receiver(plan, 1, plan.node_addresses[1], loop, core, test_buffers(plan));
	std::vector<uint64_t> times;  // the core's, of each datagram's event
	std::vector<int> order;
	receiver.start([&](int, std::vector<char> &&bytes) {
		times.push_back(core.time());
		for (int k = 0; k < 4; k++)
			if (intact(bytes, k, 10))
				order.push_back(k);
	});
	for (int k = 0; k < 4; k++)
		sender.send(1, numbered(k, 10));
	uint64_t event_ran = 0;
	bool asked = false;
	CHECK(run_until(loop, 2, [&] {
		if (times.size() == 1 && !asked) {
			asked = true;
			core.run([&] { event_ran = core.time(); });
		}
		return times.size() == 4 && event_ran;
	}));
	CHECK(order == std::vector<int>({ 0, 1, 2, 3 }) && core.counts.core_in == 4 &&
		core.counts.core_in_ns == 12 * ms);
	for (size_t k = 1; k < times.size(); k++)
		CHECK(times[k] - times[k - 1] >= 3 * ms);
	CHECK(event_ran >= times[0] + 3 * ms && event_ran <= times[1] && core.counts.core_waited == 1);
}

// Datagrams that wait for the core are each at the time when the one before freed it, to the ns, however late the loop
// gets to them. What an event sends is charged from the event's time on. The first datagram is at its stamp, when it
// came, and not when the loop read it.
TEST(core_times_do_not_add_up_the_loops_lateness)
{
	Loop loop;
	const RunPlan plan = plan_of({ free_port(), free_port() });
	EventGate at_once(loop);
	EmulatedCore core(loop, CoreCosts{ .in = 1000000, .out = 500000 });
	Endpoint sender(plan, 0, plan.node_addresses[0], loop, at_once, test_buffers(plan));
	Endpoint receiver(plan, 1, plan.node_addresses[1], loop, core, test_buffers(plan));
	EmulatedNetwork network(receiver, core, loop);
	std::vector<uint64_t> times, read;
	uint64_t free_after_send = 0;
	receiver.start([&](int, std::vector<char> &&) {
		times.push_back(core.time());
		read.push_back(device_ns());
		if (times.size() == 3) {
			network.send(0, numbered(9, 10));
			free_after_send = core.opens_at();
		}
	});
	const uint64_t start = device_ns();
	for (int k = 0; k < 6; k++)
		sender.send(1, numbered(k, 10));
	CHECK(run_until(loop, 2, [&] { return times.size() == 6; }));
	CHECK(times[0] >= start && times[0] <= read[0]);
	for (size_t k = 1; k < times.size(); k++)
		CHECK(times[k] - times[k - 1] ==
			(k == 3 ? 1500000u : 1000000u));  // after the third, its datagram out too
	CHECK(free_after_send == times[2] + 1500000);
	CHECK(core.counts.core_in == 6 && core.counts.core_out == 1);
}

// The protocol's own work is charged by the instructions that the loop's thread retires in an event. What the event did
// before a datagram it sends goes on the core before the datagram. The rest does once the event is over.
TEST(core_charges_an_events_work_by_its_instructions)
{
	CHECK(thread_counters().counts_instructions());
	Loop loop;
	EmulatedCore core(loop, CoreCosts{ .out = ms, .instruction_ps = 2000 });  // 2 ns an instruction
	uint64_t start = 0, sent = 0, charged_before = 0, charged_at_send = 0;
	core.run([&] {
		start = core.time();
		retire(1000000);
		charged_before = core.counts.core_work_ns;
		sent = core.charge_datagram_out();
		charged_at_send = core.counts.core_work_ns;
		retire(500000);
	});
	CHECK(charged_before == 0 && charged_at_send >= 2 * ms && charged_at_send < 2200000);
	CHECK(sent == start + charged_at_send + ms);  // the work before it, then the datagram
	const uint64_t rest = core.counts.core_work_ns - charged_at_send;
	CHECK(rest >= ms && rest < 1100000 && core.opens_at() == sent + rest);
	CHECK(core.counts.core_work_ns == 2 * core.counts.core_instructions && core.counts.core_out == 1);
}

// The process's own call after an event runs once, outside the event: what it does is not charged.
TEST(core_calls_after_event_outside_the_event)
{
	Loop loop;
	EmulatedCore core(loop, CoreCosts{ .in = ms, .instruction_ps = 2000 });
	std::vector<std::string> ran;
	core.after_event = [&] { ran.push_back(core.time() + 100000 < device_ns() ? "after, inside" : "after"); };
	core.take_datagram(1, [&] {
		ran.push_back("datagram");
		sleep_ns(ms);
	});
	CHECK(ran == std::vector<std::string>({ "datagram", "after" }));
	CHECK_THROWS(core.run([&] { core.take_datagram(0, [] {}); }), std::logic_error);  // none runs inside another
}

// Each datagram is late by its own span, and the time behind is the union of the spans. A burst that left late together
// counts its span once. A span apart from the one before counts whole. One that begins inside the counted time counts
// only what is past it.
TEST(core_counts_the_time_the_loop_is_behind_once)
{
	Loop loop;
	EmulatedCore core(loop, CoreCosts{ .in = 1000, .out = 1000 });
	for (int k = 0; k < 5; k++)  // sent at 100 to 104, and all left at 200
		core.record_late_datagram(100 + k, 200);
	CHECK(core.counts.core_late == 5 && core.counts.core_late_ns == 100 + 99 + 98 + 97 + 96);
	CHECK(core.counts.core_behind_ns == 100);
	core.record_late_datagram(300, 310);  // apart: whole
	CHECK(core.counts.core_behind_ns == 110);
	core.record_late_datagram(305, 330);  // from inside what is counted: only 310 to 330
	CHECK(core.counts.core_behind_ns == 130);
	core.record_late_datagram(320, 330);  // within it: nothing more
	CHECK(core.counts.core_behind_ns == 130 && core.counts.core_late == 8);
}
