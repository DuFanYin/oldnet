// Tests of an endpoint on its loop (runtime/udp_network.h): whom a datagram came from, where a requester is, and what
// is lost.
#include "device/clock.h"
#include "runtime/udp_network.h"

#include <chrono>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "common/line.h"
#include "device/clock.h"
#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"
#include "runtime/input_gate.h"
#include "tests/runtime/harness.h"

namespace {

// What came to an endpoint: from whom, and the bytes.
struct Inbox {
	struct Entry {
		int sender;
		std::vector<char> bytes;
	};
	std::vector<Entry> entries;

	std::function<void(DatagramInput &&)> deliver()
	{
		return [this](DatagramInput &&datagram) {
			entries.push_back({ datagram.sender, std::move(datagram.bytes) });
		};
	}
};

// A datagram of the protocol that says a requester sent it.
std::vector<char> datagram_of_requester(const RunPlan &plan, int requester)
{
	Datagram datagram;
	datagram.sender = requester;
	return encode(datagram,
		make_group_id(plan.layout, make_group_config(plan.settings, plan.shape), make_timing(plan.settings)));
}

}  // namespace

// A datagram from one node to another comes whole, and from the node at the address that it came from. One to the node
// itself, and one that is longer than the protocol's, are lost and not sent.
TEST(udp_network_gives_each_datagram_with_the_node_it_came_from)
{
	Loop loop;
	const RunPlan plan = plan_of({ free_port(), free_port() });
	InputGate gate(loop);
	UdpNetwork first(plan, 0, plan.node_addresses[0], loop, gate, test_buffers(plan));
	UdpNetwork second(plan, 1, plan.node_addresses[1], loop, gate, test_buffers(plan));
	Inbox at_first, at_second;
	first.start(at_first.deliver());
	second.start(at_second.deliver());
	first.send(1, numbered(1, 100));
	second.send(0, numbered(2, max_datagram_bytes));
	CHECK(run_until(loop, [&] { return at_first.entries.size() == 1 && at_second.entries.size() == 1; }));
	CHECK(at_second.entries[0].sender == 0 && intact(at_second.entries[0].bytes, 1, 100));
	CHECK(at_first.entries[0].sender == 1 && intact(at_first.entries[0].bytes, 2, max_datagram_bytes));
	CHECK(first.counts().out_udp == 1 && first.counts().in_udp == 1 && first.counts().out_bytes == 100 &&
		first.counts().in_bytes == max_datagram_bytes);
	first.send(0, numbered(3, 10));
	first.send(1, numbered(4, max_datagram_bytes + 1));
	CHECK(first.counts().lost == 2 && first.counts().out_udp == 1);
}

// Each datagram says how long it waited for the process to read it, from when the kernel took it in.
TEST(udp_network_says_how_long_a_datagram_waited_to_be_read)
{
	Loop loop;
	const RunPlan plan = plan_of({ free_port(), free_port() });
	InputGate gate(loop);
	UdpNetwork sender(plan, 0, plan.node_addresses[0], loop, gate, test_buffers(plan));
	UdpNetwork receiver(plan, 1, plan.node_addresses[1], loop, gate, test_buffers(plan));
	std::vector<common::Duration> waits;
	receiver.start([&](DatagramInput &&datagram) { waits.push_back(datagram.waited); });
	sender.send(1, numbered(1, 10));
	const uint64_t sent_at = device::device_ns();
	std::this_thread::sleep_for(std::chrono::milliseconds(30));
	CHECK(run_until(loop, [&] { return waits.size() == 1; }));
	const uint64_t read_by = device::device_ns();
	// On the loopback it is taken in as it is sent.
	CHECK(waits[0] >= common::Duration::from_ms(25) && waits[0].ns() <= read_by - sent_at + common::ms_to_ns(1));
}

// A node sends a requester nothing before it has heard from it. From then on the requester is where its last datagram
// came from: restarted at another port, it is found there, and another requester at its old port is itself. A
// datagram that is neither from a node's address nor one of the protocol's is dropped.
TEST(udp_network_learns_a_requesters_address_from_its_datagrams)
{
	Loop loop;
	const uint16_t old_port = free_port(), new_port = free_port();
	const RunPlan plan = plan_of({ free_port() });  // node 0. The requesters are from 1 on
	InputGate gate(loop);
	const auto endpoint_at = [&](int id, uint16_t port) {
		return UdpNetwork(plan, id, EndpointAddress{ loopback, port }, loop, gate, test_buffers(plan));
	};
	UdpNetwork node(plan, 0, plan.node_addresses[0], loop, gate, test_buffers(plan));
	Inbox at_node;
	node.start(at_node.deliver());
	{
		UdpNetwork requester = endpoint_at(1, old_port);
		Inbox at_requester;
		requester.start(at_requester.deliver());
		node.send(1, numbered(0, 10));
		CHECK(node.counts().lost == 1);
		requester.send(0, numbered(1, 10));  // none of the protocol's
		requester.send(0, datagram_of_requester(plan, 1));
		CHECK(run_until(loop, [&] { return at_node.entries.size() == 1; }));
		CHECK(at_node.entries[0].sender == 1 && node.counts().in_unknown == 1);
		node.send(1, numbered(2, 10));
		CHECK(run_until(loop, [&] { return at_requester.entries.size() == 1; }));
		CHECK(at_requester.entries[0].sender == 0 && intact(at_requester.entries[0].bytes, 2, 10) &&
			node.counts().lost == 1);
	}
	{
		UdpNetwork another = endpoint_at(2, old_port);
		Inbox at_another;
		another.start(at_another.deliver());
		another.send(0, datagram_of_requester(plan, 2));
		CHECK(run_until(loop, [&] { return at_node.entries.size() == 2; }));
		CHECK(at_node.entries[1].sender == 2);
		node.send(2, numbered(3, 10));
		CHECK(run_until(loop, [&] { return at_another.entries.size() == 1; }));
		CHECK(intact(at_another.entries[0].bytes, 3, 10));
	}
	UdpNetwork requester = endpoint_at(1, new_port);
	Inbox at_requester;
	requester.start(at_requester.deliver());
	requester.send(0, datagram_of_requester(plan, 1));
	CHECK(run_until(loop, [&] { return at_node.entries.size() == 3; }));
	node.send(1, numbered(4, 10));
	CHECK(run_until(loop, [&] { return at_requester.entries.size() == 1; }));
	CHECK(at_node.entries[2].sender == 1 && intact(at_requester.entries[0].bytes, 4, 10));
}

// The counts stand on a line in the order of the struct, each by its name there, after a prefix if one is given.
// Programs read them (experiments.run).
TEST(udp_network_counts_are_on_their_line_by_name)
{
	UdpNetwork::Counts counts;
	counts.in_udp = 1;
	counts.lost = 9;
	counts.lost_at_buffer = 2;
	CHECK(common::Line("counts net").add(counts, "x_").put("y", 3).str() ==
		"counts net x_in_udp=1 x_in_bytes=0 x_out_udp=0 x_out_bytes=0 x_lost=9 x_lost_at_buffer=2 x_in_unknown=0 y=3");
}
