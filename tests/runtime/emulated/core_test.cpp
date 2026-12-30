// Tests of the small device's core as a node's loop charges it (runtime/emulated/core.h).
#include "runtime/emulated/core.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "device/clock.h"
#include "runtime/emulated/network.h"
#include "runtime/input_gate.h"
#include "runtime/udp_network.h"
#include "tests/runtime/emulated/harness.h"
#include "tests/runtime/harness.h"
#include "tests/waiting.h"

constexpr uint64_t ms = 1000000;

// A datagram is read once the core has done what the one before it was charged. An input that came meanwhile waits for
// that too, and runs before the next datagram.
TEST(core_runs_an_input_once_what_was_charged_before_it_is_done)
{
	Loop loop;
	const RunPlan plan = plan_of({ free_port(), free_port() });
	InputGate at_once(loop);
	EmulatedCore core(loop, CoreCosts{ .datagram_in_ns = 3 * ms });
	UdpNetwork sender(plan, 0, plan.node_addresses[0], loop, at_once, test_buffers(plan));
	UdpNetwork receiver(plan, 1, plan.node_addresses[1], loop, core, test_buffers(plan));
	std::vector<uint64_t> times;  // the core's, of each datagram's input
	std::vector<int> order;
	uint64_t event_ran = 0;
	receiver.start([&](protocol::DatagramInput &&datagram) {
		times.push_back(core.time());
		for (int k = 0; k < 4; k++)
			if (intact(datagram.bytes, k, 10))
				order.push_back(k);
		if (times.size() == 1)
			loop.post([&] {
				core.run([&] { event_ran = core.time(); });
				loop.stop();
			});
	});
	{
		const FrozenClock frozen;  // the input comes before the core is done with the first datagram
		for (int k = 0; k < 4; k++)
			sender.send(1, numbered(k, 10));
		CHECK(run_to_stop(loop) && times.size() == 1 && !event_ran);
	}
	CHECK(run_until(loop, [&] { return times.size() == 4 && event_ran; }));
	CHECK(order == std::vector<int>({ 0, 1, 2, 3 }) && core.counts.core_in == 4 &&
		core.counts.core_in_ns == 12 * ms);
	for (size_t k = 1; k < times.size(); k++)
		CHECK(times[k] - times[k - 1] >= 3 * ms);
	CHECK(event_ran >= times[0] + 3 * ms && event_ran <= times[1] && core.counts.core_waited == 1);
}

// The first of the datagrams that came together is at the time when they came, and each next one at the time when the
// one before freed the core, to the ns, however late the loop gets to them: here a second late. What an input sends is
// charged from the input's time on.
TEST(core_times_do_not_add_up_the_loops_lateness)
{
	Loop loop;
	EmulatedCore core(loop, CoreCosts{ .datagram_in_ns = ms, .datagram_out_ns = ms / 2 });
	NotedNetwork noted;
	EmulatedNetwork network(noted, core, loop);
	const uint64_t came = device_ns() - 1000 * ms;
	std::vector<uint64_t> times;
	for (int k = 0; k < 6; k++)
		core.take_datagram(came, [&] {
			times.push_back(core.time());
			if (times.size() == 3) {
				network.send(0, numbered(9, 10));
				CHECK(core.opens_at() == core.time() + ms + ms / 2);
			}
		});
	const uint64_t fourth = came + 3 * ms + ms / 2;  // after the datagram that the third sent, too
	CHECK(times == std::vector<uint64_t>({ came, came + ms, came + 2 * ms, fourth, fourth + ms, fourth + 2 * ms }));
	CHECK(core.opens_at() == fourth + 3 * ms && core.counts.core_in == 6 && core.counts.core_out == 1);
}

// A datagram's input is at the time when it reached the endpoint's socket, and not at the later one when the loop read
// it. The kernel does not stamp the first ones (enable_arrival_times), so datagrams are sent until one is at its time.
TEST(core_begins_with_a_datagram_when_it_came_to_the_endpoint)
{
	Loop loop;
	const RunPlan plan = plan_of({ free_port(), free_port() });
	InputGate at_once(loop);
	EmulatedCore core(loop, CoreCosts{ .datagram_in_ns = 1000 });
	UdpNetwork sender(plan, 0, plan.node_addresses[0], loop, at_once, test_buffers(plan));
	UdpNetwork receiver(plan, 1, plan.node_addresses[1], loop, core, test_buffers(plan));
	uint64_t began = 0;
	receiver.start([&](protocol::DatagramInput &&) {
		began = core.time();
		loop.stop();
	});
	CHECK(tests::wait_until([&] {
		const uint64_t before = device_ns();
		sender.send(1, numbered(1, 10));
		const uint64_t after = device_ns();
		CHECK(run_to_stop(loop) && began >= before);
		return began <= after;
	}));
}

// The protocol's own work is charged by the instructions that the loop's thread retires in an input. What the input did
// before a datagram it sends goes on the core before the datagram. The rest does once the input is over.
TEST(core_charges_an_inputs_work_by_its_instructions)
{
	CHECK(thread_counters().can_count_instructions());
	Loop loop;
	EmulatedCore core(loop, CoreCosts{ .datagram_out_ns = ms, .instruction_ps = 2000 });  // 2 ns an instruction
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

// The process's own call after an input runs once, outside the input: what it does is not charged.
TEST(core_calls_after_input_outside_the_input)
{
	Loop loop;
	EmulatedCore core(loop, CoreCosts{ .datagram_in_ns = ms, .instruction_ps = 2000 });
	std::vector<std::string> ran;
	core.after_input = [&] {
		const uint64_t now = device_ns();
		ran.push_back(core.time() < now ? "after, inside" : "after");  // inside, the core's time is the input's
	};
	core.take_datagram(1, [&] { ran.push_back("datagram"); });
	CHECK(ran == std::vector<std::string>({ "datagram", "after" }));
	CHECK_THROWS(core.run([&] { core.take_datagram(0, [] {}); }), std::logic_error);  // none runs inside another
}

// Each datagram is late by its own span, and the time behind is the union of the spans. A burst that left late together
// counts its span once. A span apart from the one before counts whole. One that begins inside the counted time counts
// only what is past it.
TEST(core_counts_the_time_the_loop_is_behind_once)
{
	Loop loop;
	EmulatedCore core(loop, CoreCosts{ .datagram_in_ns = 1000, .datagram_out_ns = 1000 });
	for (uint64_t k = 0; k < 5; k++)  // sent at 100 to 104, and all left at 200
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
