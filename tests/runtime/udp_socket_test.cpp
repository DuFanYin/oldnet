// Tests of UDP sockets on the loopback (runtime/udp_socket.h): their buffers, the limits on these, and what a read
// gives.
#include "runtime/udp_socket.h"

#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <format>
#include <fstream>
#include <string>
#include <vector>

#include "common/file_descriptor.h"
#include "common/numbers.h"
#include "device/clock.h"
#include "device/network.h"
#include "planning/sockets.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"
#include "tests/runtime/harness.h"
#include "tests/waiting.h"

using namespace planning;
using tests::wait_until;

namespace {

// 14 stages of 16 shards, with so many nodes a shard.
Layout layout_of(int nodes_per_shard) { return make_block_layout(14, 16, nodes_per_shard * 224, 1); }

UdpBuffers buffers_of_a_node() { return udp_room(device::NetworkSpec{}, Settings{}, layout_of(1), {}); }

// Which come at once to a node of that layout with one node a shard: the asks of its counterparts and its own, each
// once and again, 2 (2 x 31 + 13); those asked whether they are there for a range, 32 + 2 x 5 - 1; the gossip, 8 x 2 +
// 2; the requesters', 2 x 16.
constexpr int messages = 150 + 41 + 18 + 32;
// 100 Mbit/s down and 20 up for 50 ms, in datagrams of 1280 bytes, and one more of each.
constexpr int pieces_in = 488 + 1, pieces_out = 97 + 1;

int64_t host_limit(const char *name)
{
	std::ifstream file(std::string("/proc/sys/net/core/") + name);
	int64_t limit = 0;
	file >> limit;
	return limit;
}

// The next datagram of a socket, waited for.
UdpReadResult read_next(const common::FileDescriptor &socket)
{
	UdpReadResult read;
	CHECK(wait_until([&] {
		read = read_udp(socket.number());
		return !read.is_empty;
	}));
	return read;
}

}  // namespace

// A node's buffers hold what its link carries each way in two of the protocol's ticks, and the messages of that time.
// With five nodes a shard these are the messages of the four others of its shard too, an ask and an answer each, and a
// second datagram for each column of how long ago the nodes were heard, 8 + 2. They are not a message a node.
TEST(udp_socket_buffers_are_for_what_comes_in_two_ticks)
{
	const Settings settings;
	CHECK(max_messages_at_once(settings, layout_of(1)) == messages);
	CHECK(max_messages_at_once(settings, layout_of(5)) == messages + 2 * 4 + 10);
	const UdpBuffers buffers = buffers_of_a_node();
	CHECK(buffers.receive_bytes == (pieces_in + messages) * datagram_charge);
	CHECK(buffers.send_bytes == (pieces_out + messages) * datagram_charge);
}

// The kernel counts a socket's buffers as the budget does, and never larger. A socket keeps as many of the protocol's
// longest datagrams as its buffer was counted for.
TEST(udp_socket_has_the_buffers_that_were_counted)
{
	const UdpBuffers buffers = buffers_of_a_node();
	const uint16_t port = free_port();
	const common::FileDescriptor receiver = bind_udp(loopback, port, buffers),
				     sender = bind_udp(loopback, free_port(), buffers);
	int in = 0, out = 0;
	socklen_t size = sizeof(int);
	CHECK(getsockopt(receiver.number(), SOL_SOCKET, SO_RCVBUF, &in, &size) == 0);
	CHECK(getsockopt(receiver.number(), SOL_SOCKET, SO_SNDBUF, &out, &size) == 0);
	CHECK(in <= buffers.receive_bytes && out <= buffers.send_bytes);
	if (geteuid() == 0)
		CHECK(in == buffers.receive_bytes && out == buffers.send_bytes);
	const sockaddr_in to = make_socket_address(loopback, port).value();
	for (int k = 0; k < pieces_in + messages; k++)
		CHECK(send_udp(sender.number(), to, numbered(1, max_datagram_bytes)) == 0);
	int kept = 0;
	CHECK(wait_until([&] {
		while (!read_udp(receiver.number()).is_empty)
			kept++;
		return kept == pieces_in + messages;
	}),
		std::format("{} kept", kept));
}

// A buffer that the host does not give (it is over the host's limit, and the process may not force it) is refused by
// name. So is one that the device would not give, also where the host does. The node does not start with a smaller one.
TEST(udp_socket_refuses_a_buffer_over_the_hosts_limit_or_the_devices)
{
	const UdpBuffers buffers = buffers_of_a_node();
	CHECK(check_host_buffers(buffers).has_value());
	const int64_t rmem = host_limit("rmem_max"), wmem = host_limit("wmem_max");
	CHECK(rmem > 0 && wmem > 0);
	const common::FileDescriptor probe(socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0));
	const int over = common::narrow<int>(std::min<int64_t>(2 * rmem, INT32_MAX));
	const bool may_force = setsockopt(probe.number(), SOL_SOCKET, SO_RCVBUFFORCE, &over, sizeof(over)) == 0;
	const auto names = [](const std::string &why, const char *what) { return why.find(what) != std::string::npos; };
	for (const bool is_receive : { true, false }) {
		UdpBuffers large = buffers;
		(is_receive ? large.receive_bytes : large.send_bytes) = 4 * (is_receive ? rmem : wmem);
		const std::string limit = is_receive ? "net.core.rmem_max" : "net.core.wmem_max";
		const std::string why = check_host_buffers(large).error_or("");
		CHECK(may_force ? why.empty() : names(why, limit.c_str()));
		large.limits = { 2 * rmem - 1, 2 * wmem - 1 };
		CHECK(names(check_host_buffers(large).error_or(""), ("the device's " + limit).c_str()));
		CHECK(buffers_refusal(large) == check_host_buffers(large).error_or(""));
	}
	UdpBuffers limited = buffers;
	limited.limits = { buffers.receive_bytes / 2,
		buffers.send_bytes / 2 };  // the bytes that are asked for, just allowed
	CHECK(buffers_refusal(limited).empty() && check_host_buffers(limited).has_value());
	limited.limits.max_receive_bytes--;
	CHECK(names(buffers_refusal(limited),
		std::format("receive buffer asks {} bytes, more than the device's net.core.rmem_max, {}",
			buffers.receive_bytes / 2, buffers.receive_bytes / 2 - 1)
			.c_str()));
	limited.limits = { buffers.receive_bytes / 2, buffers.send_bytes / 2 - 1 };
	CHECK(names(buffers_refusal(limited), "send buffer"));
}

// A read of an empty socket says so. One that finds a datagram longer than the protocol's gives none, and does not call
// the socket empty: the next one is still there.
TEST(udp_socket_read_tells_an_empty_socket_from_a_datagram_that_is_lost)
{
	const UdpBuffers buffers = buffers_of_a_node();
	const uint16_t port = free_port(), from_port = free_port();
	const common::FileDescriptor receiver = bind_udp(loopback, port, buffers),
				     sender = bind_udp(loopback, from_port, buffers);
	const sockaddr_in to = make_socket_address(loopback, port).value();
	CHECK(read_udp(receiver.number()).is_empty);
	CHECK(send_udp(sender.number(), to, numbered(1, max_datagram_bytes + 1)) == 0);
	CHECK(send_udp(sender.number(), to, numbered(2, max_datagram_bytes)) == 0);
	const UdpReadResult longer = read_next(receiver), longest = read_next(receiver);
	CHECK(!longer.is_empty && !longer.datagram);
	CHECK(!longest.is_empty && longest.datagram && intact(longest.datagram->bytes, 2, max_datagram_bytes));
	CHECK(ntohs(longest.datagram->from.sin_port) == from_port && longest.datagram->arrived_at == 0);
	CHECK(read_udp(receiver.number()).is_empty);
}

// If the kernel was asked to stamp a socket's datagrams, each has the time when it reached the socket, and not the
// later one when it was read. The kernel does not begin at once, so datagrams are sent until one has its time.
TEST(udp_socket_tells_when_a_datagram_arrived_once_arrival_times_are_enabled)
{
	const UdpBuffers buffers = buffers_of_a_node();
	const uint16_t port = free_port();
	const common::FileDescriptor receiver = bind_udp(loopback, port, buffers),
				     sender = bind_udp(loopback, free_port(), buffers);
	const sockaddr_in to = make_socket_address(loopback, port).value();
	enable_arrival_times(receiver.number());
	CHECK(wait_until([&] {
		const uint64_t before = device::device_ns();
		CHECK(send_udp(sender.number(), to, numbered(3, 10)) == 0);
		const uint64_t after = device::device_ns();
		const UdpReadResult read = read_next(receiver);
		CHECK(read.datagram && read.datagram->arrived_at >= before);
		return read.datagram->arrived_at <= after;
	}));
}
