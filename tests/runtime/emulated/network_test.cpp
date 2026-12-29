// Tests of the network as the small device's core sends on it (runtime/emulated/network.h).
#include "runtime/emulated/network.h"

#include <cstdint>
#include <utility>
#include <vector>

#include "common/numbers.h"
#include "device/clock.h"
#include "runtime/input_gate.h"
#include "runtime/udp_network.h"
#include "tests/runtime/emulated/harness.h"
#include "tests/runtime/harness.h"

constexpr uint64_t ms = 1000000;

// The datagrams leave in the order they were sent, each once the core has sent it, or release_early before. The network
// is given none before that, and their bytes are held meanwhile.
TEST(network_holds_a_datagram_until_the_core_has_sent_it)
{
	Loop loop;
	EmulatedCore core(loop, CoreCosts{ .datagram_out_ns = 2 * ms });
	NotedNetwork noted;
	EmulatedNetwork network(noted, core, loop);
	const uint64_t start = device_ns();
	{
		const FrozenClock frozen;  // all four are sent before the core has sent the first
		for (int k = 0; k < 4; k++)
			network.send(k, numbered(k, 10));
		CHECK(noted.sent.empty() && network.waiting_bytes() == 40);
	}
	CHECK(core.counts.core_out == 4 && core.counts.core_held == 4 && core.counts.core_held_most_bytes == 40);
	CHECK(core.opens_at() >= start + 8 * ms);
	CHECK(run_until(loop, [&] { return noted.sent.size() == 4; }));
	CHECK(network.waiting_bytes() == 0);
	for (int k = 0; const NotedNetwork::Sent &sent : noted.sent) {
		CHECK(sent.to == k && intact(sent.bytes, k, 10));
		k++;
		CHECK(sent.at >= start + common::narrow<uint64_t>(k) * 2 * ms - EmulatedNetwork::release_early);
	}
}

// A datagram that the core has sent within release_early from now goes on at once: no timer is set for it. The core is
// charged for each, also for one that the network cannot send.
TEST(network_passes_a_datagram_on_at_once_if_the_core_is_nearly_done)
{
	Loop loop;
	EmulatedCore core(loop, CoreCosts{ .datagram_out_ns = 1000 });
	NotedNetwork noted;
	EmulatedNetwork network(noted, core, loop);
	network.send(7, numbered(1, 10));
	CHECK(noted.sent.size() == 1 && noted.sent[0].to == 7 && core.counts.core_held == 0 &&
		network.waiting_bytes() == 0);

	const RunPlan plan = plan_of({ free_port() });
	InputGate at_once(loop);
	UdpNetwork udp_network(plan, 0, plan.node_addresses[0], loop, at_once, test_buffers(plan));
	EmulatedNetwork real(udp_network, core, loop);
	real.send(1, numbered(2, 10));  // a requester that the endpoint has not heard from
	CHECK(udp_network.counts().lost == 1 && udp_network.counts().out_udp == 0 && core.counts.core_out == 2);
}
