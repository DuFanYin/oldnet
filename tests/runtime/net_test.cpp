// Tests of the network's sockets on the loopback (runtime/net.h): a UDP socket's buffers, and the device's limits on them.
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
#include "runtime/run_plan.h"

using namespace device;
using namespace model;
using namespace protocol;
using namespace runtime;

// A UDP socket's buffers as the budget counts them: the room the protocol asks (protocol::datagram_room), each datagram
// charged datagram_charge (udp_buffers). In: what may come at once, a chunk's values in pieces, what it asked in pieces
// (its link down's window), a chunk's rows of the tables and the small datagrams; out: what the protocol's link up lets go at once, the same whatever
// the layout (its pacing holds the rest). The kernel's count of a buffer is no more (twice what it is asked: the same, when the size may be forced),
// and a socket bound with them keeps that many pieces
TEST(udp_buffers)
{
	const Layout layout = block_layout(14, 16, 224, 3);	// a node a shard
	const Link link;
	const Settings set;
	// a partial sum a token, what a stage hands on, the head's input, a token's rows of the tables
	auto room = [&](const Layout &l) { return datagram_room(l, link, set, 8192, 32768, 8192, 3328); };
	const DatagramRoom r = room(layout);
	const UdpBuffers b = udp_buffers(r.in, r.out, {});
	auto pieces = [&](size_t bytes) { return (int)((bytes + (size_t)link.piece_max() - 1) / (size_t)link.piece_max()); };
	const int input = pieces(8 * 32768), partial = pieces(8 * 8192), head = pieces(8192), rows = pieces(8 * 3328);
	const int window = Downlink(link, set).window(2 * ms_ns(set.trip_ms));	// asked in pieces: the longest round trip's
	// in: a chunk's input, 8 x 32 KiB, in pieces of piece_max; on a partner of the head, the 16 shards' of stage 0 its
	// best; the stage's 15 others' partial sums and the stage before's 16 of its handoff, a chunk's each; the head's:
	// the other 15 partners' on the last stage, a datagram each (17 bests, 136 bytes), more than the head's input
	// elsewhere; what it asked in pieces, its link down's window, and a chunk's rows (any node may be put on a stage that
	// reads tables it does not hold), whatever the layout
	CHECK(window > link.burst_pieces() && r.in == input + 16 + (15 + 16) * partial + 15 + window + rows + small_datagrams &&
	      b.in == r.in * datagram_charge);
	// out: the link's, two segments of its way up of the smallest datagrams (Link::send_buffer_datagrams), whatever the
	// layout and the values' sizes
	CHECK(r.out == link.send_buffer_datagrams() && b.out == r.out * datagram_charge);
	// one shard a stage: the last stage the partner of the 13 others, no other partner; the head's input elsewhere
	const DatagramRoom one = room(block_layout(14, 1, 14, 3));
	CHECK(one.in == input + 13 + head + window + rows + small_datagrams && one.out == r.out);
	// two stages of 70 shards: a partner gives the best of 70, 568 bytes, a datagram; the handoff's 70 partial sums
	const DatagramRoom wide = room(block_layout(2, 70, 140, 1));
	CHECK(wide.in == input + 70 + (69 + 70) * partial + 69 + window + rows + small_datagrams && wide.out == r.out);
	CHECK(room(block_layout(1, 1, 1, 1)).in == input + window + rows + small_datagrams);
	const int fd = udp_bind(lo, free_port(), b);
	int in = 0, out = 0;
	socklen_t n = sizeof(int);
	CHECK(getsockopt(fd, SOL_SOCKET, SO_RCVBUF, &in, &n) == 0 && getsockopt(fd, SOL_SOCKET, SO_SNDBUF, &out, &n) == 0);
	CHECK(in <= b.in && out <= b.out);
	if (geteuid() == 0)
		CHECK(in == b.in && out == b.out);
	// the buffer keeps the datagrams it is counted for: that many pieces sent to it, none read, all come
	sockaddr_in to{};
	socklen_t tl = sizeof(to);
	CHECK(getsockname(fd, (sockaddr *)&to, &tl) == 0);
	const int tx = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
	const std::vector<char> piece(sizeof(MsgHeader) + link.datagram_max, 'p');
	const int want = 219 + small_datagrams;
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
		CHECK(forced ? why.empty() : why.find(k == 1 ? "net.core.wmem_max" : "net.core.rmem_max") != std::string::npos);
		// never beyond the device's limit (the plan's socket_max), even where it may be forced: named, not asked
		big.max = { 2 * rmem - 1, 2 * wmem - 1 };
		CHECK(udp_bufs_short(big).find(k == 1 ? "the device's net.core.wmem_max" : "the device's net.core.rmem_max") !=
		      std::string::npos);
		CHECK(bufs_over(big) == udp_bufs_short(big));
	}
	// the budget's check of the device's limits (bufs_over): the receive buffer and the send buffer against them; at the
	// limits they fit
	UdpBuffers dev = b;
	dev.max = { b.in / 2, b.out / 2 };
	CHECK(bufs_over(dev).empty() && udp_bufs_short(dev).empty());
	dev.max.rmem = b.in / 2 - 1;
	CHECK(bufs_over(dev).find(std::format("receive buffer asks {} bytes, more than the device's net.core.rmem_max, {}", b.in / 2,
					      b.in / 2 - 1)) != std::string::npos);
	dev.max = { b.in / 2, b.out / 2 - 1 };
	CHECK(bufs_over(dev).find("send buffer") != std::string::npos);
}

