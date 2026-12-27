// Tests of the network's sockets on the loopback (runtime/net.h): a UDP socket's buffers, and the device's limits on
// them.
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
#include <sys/ioctl.h>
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
using namespace planning;
using namespace protocol;
using namespace runtime;

// A UDP socket's buffers as the budget counts them (planning/sockets.h): the room a node keeps (udp_room), each
// datagram charged datagram_charge (udp_buffers). Each way, what its link carries in two of the protocol's ticks, in
// datagrams of the least MTU, and the messages of that time (max_messages_at_once), which is of those that speak to a
// node and not of all the nodes. The kernel's count of a buffer is no more (twice what it is asked: the same, when the
// size may be forced), and a socket bound with them keeps that many datagrams
TEST(udp_buffers)
{
	const device::NetworkSpec network;
	const Settings set;
	const Layout a_node_a_shard = make_block_layout(14, 16, 224, 1);
	const UdpBuffers b = udp_room(network, set, a_node_a_shard, {});
	// 14 stages of 16 shards, a node each: its counterparts' asks and its own, each once and again, 2 (2 x 31 +
	// 13); those asked whether they are there for a range, 32 + 2 x 5 - 1; the gossip, 8 x 2 + 2; the requesters',
	// 2 x 16
	const int messages = 150 + 41 + 18 + 32;
	CHECK(max_messages_at_once(network, set, a_node_a_shard) == messages);
	// 100 Mbit/s down and 20 up for 50 ms, in datagrams of 1280 bytes: 488 and 97 (and one more), and the messages
	CHECK(b.in == (488 + 1 + messages) * datagram_charge && b.out == (97 + 1 + messages) * datagram_charge);
	// Five times the nodes, five a shard: the four others of the shard, an ask and an answer each, and a second
	// datagram for each column of how long ago a node was heard, 8 + 2. Not a datagram a node
	CHECK(max_messages_at_once(network, set, make_block_layout(14, 16, 5 * 224, 1)) == messages + 2 * 4 + 10);
	const int fd = udp_bind(lo, free_port(), b);
	int in = 0, out = 0;
	socklen_t n = sizeof(int);
	CHECK(getsockopt(fd, SOL_SOCKET, SO_RCVBUF, &in, &n) == 0 &&
		getsockopt(fd, SOL_SOCKET, SO_SNDBUF, &out, &n) == 0);
	CHECK(in <= b.in && out <= b.out);
	if (geteuid() == 0)
		CHECK(in == b.in && out == b.out);
	// the buffer keeps the datagrams it is counted for: that many of the protocol's largest sent to it, none read,
	// all come
	sockaddr_in to{};
	socklen_t tl = sizeof(to);
	CHECK(getsockname(fd, (sockaddr *)&to, &tl) == 0);
	const int tx = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
	const std::vector<char> piece(max_datagram, 'p');
	const int want = 488 + 1 + messages;
	for (int k = 0; k < want; k++)
		CHECK(sendto(tx, piece.data(), piece.size(), 0, (sockaddr *)&to, sizeof(to)) == (ssize_t)piece.size());
	std::this_thread::sleep_for(std::chrono::milliseconds(50));
	std::vector<char> got(piece.size() + 1);
	int kept = 0;
	while (recv(fd, got.data(), got.size(), MSG_DONTWAIT) == (ssize_t)piece.size())
		kept++;
	CHECK(kept == want);
	close(tx);
	close(fd);
	// a size the kernel does not give (over the host's limit, unless it may be forced) is named, never taken short:
	// the node does not start (udp_bufs_short)
	CHECK(udp_bufs_short(b).empty());
	auto limit = [](const char *name) {
		std::ifstream f(std::string("/proc/sys/net/core/") + name);
		int64_t v = 0;
		f >> v;
		return v;
	};
	const int64_t rmem = limit("rmem_max"), wmem = limit("wmem_max");
	CHECK(rmem > 0 && wmem > 0);
	const int probe = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
	const int half = (int)std::min<int64_t>(2 * rmem, INT32_MAX);
	const bool forced = setsockopt(probe, SOL_SOCKET, SO_RCVBUFFORCE, &half, sizeof(half)) == 0;
	close(probe);
	for (int k = 0; k < 2; k++) {
		UdpBuffers big = b;
		(k == 0 ? big.in : big.out) = 4 * (k == 1 ? wmem : rmem);
		const std::string why = udp_bufs_short(big);
		CHECK(forced ? why.empty()
			     : why.find(k == 1 ? "net.core.wmem_max" : "net.core.rmem_max") != std::string::npos);
		// never beyond the device's limit (the plan's socket_max), even where it may be forced: named, not
		// asked
		big.max = { 2 * rmem - 1, 2 * wmem - 1 };
		CHECK(udp_bufs_short(big).find(k == 1 ? "the device's net.core.wmem_max"
						      : "the device's net.core.rmem_max") != std::string::npos);
		CHECK(buffers_refusal(big) == udp_bufs_short(big));
	}
	// the budget's check of the device's limits (buffers_refusal): the receive buffer and the send buffer against
	// them; at the limits they fit
	UdpBuffers dev = b;
	dev.max = { b.in / 2, b.out / 2 };
	CHECK(buffers_refusal(dev).empty() && udp_bufs_short(dev).empty());
	dev.max.rmem = b.in / 2 - 1;
	CHECK(buffers_refusal(dev).find(
		      std::format("receive buffer asks {} bytes, more than the device's net.core.rmem_max, {}",
			      b.in / 2, b.in / 2 - 1)) != std::string::npos);
	dev.max = { b.in / 2, b.out / 2 - 1 };
	CHECK(buffers_refusal(dev).find("send buffer") != std::string::npos);
}
