// Tests of the network on the loopback (runtime/net.h): connections, budgets, buffers.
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
#include "runtime/node/fetch.h"
#include "runtime/node/rows.h"
#include "runtime/run_plan.h"

using namespace device;
using namespace model;
using namespace protocol;
using namespace runtime;

namespace {

// n endpoints on loop, the plan's nodes, each counting the messages it gets (got[k]); the tests of conn_max are of
// endpoint 0's (each other makes one connection at most)
struct Many {
	std::vector<int> ports;
	RunPlan plan;
	std::vector<int> got;
	std::vector<std::unique_ptr<Endpoint>> e;
	Many(Loop &loop, int n) : got(n, 0)
	{
		for (int k = 0; k < n; k++)
			ports.push_back(free_port());
		plan = plan_of(ports);
		for (int k = 0; k < n; k++) {
			e.push_back(std::make_unique<Endpoint>(plan, k, lo, ports[k], loop, [this, k](Msg &&) { got[k]++; }));
			e.back()->start();
		}
	}
};

}	// namespace

// messages of every size, some written in many pieces (3 MiB, the socket's buffer 32 KiB) and read across
// turns: all come, whole and in order (sent so that what waits keeps within out_budget: test_budget)
TEST(messages_in_order)
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	const RunPlan plan = plan_of({ pa, pb });
	std::vector<Msg> got;
	Endpoint a(plan, 0, lo, pa, loop, [](Msg &&) {});
	Endpoint b(plan, 1, lo, pb, loop, [&](Msg &&m) { got.push_back(std::move(m)); });
	a.start();
	b.start();
	auto size = [](int k) { return k % 50 == 7 ? (size_t)(3u << 20) + k : (size_t)(k * 997) % 5000; };
	size_t sent = 0;	// the bytes sent and not yet come: at most what waits at a, so a's budget is never passed
	for (int k = 0; k < 200; k++) {
		if (sent + sizeof(MsgHeader) + size(k) > Endpoint::out_budget) {
			CHECK(run_until(loop, 5, [&] { return got.size() == (size_t)k; }));
			sent = 0;
		}
		a.send(1, numbered(k, size(k)));
		sent += sizeof(MsgHeader) + size(k);
	}
	CHECK(run_until(loop, 10, [&] { return got.size() == 200; }));
	for (int k = 0; k < 200; k++)
		CHECK(intact(got[k], k, size(k)));
	CHECK(a.counts.lost == 0 && a.connections_out() == 1 && b.connections_in() == 1);
}

// nobody listens: the connect given up after connect_timeout_s, the message lost; for connect_timeout_s after, the messages to
// that peer lost at once; the one after that makes a new connection
TEST(port_closed)
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	const RunPlan plan = plan_of({ pa, pb });
	Endpoint a(plan, 0, lo, pa, loop, [](Msg &&) {});
	a.start();
	const uint64_t t0 = device_ns();
	a.send(1, numbered(0, 10));
	CHECK(a.connections_out() == 1);
	CHECK(run_until(loop, 3, [&] { return a.counts.lost == 1; }));
	CHECK(since(t0) >= connect_timeout_s * 0.95 && since(t0) < connect_timeout_s + 0.5);
	CHECK(a.connections_out() == 0);
	a.send(1, numbered(1, 10));
	CHECK(a.counts.lost == 2 && a.connections_out() == 0);
	run_until(loop, connect_timeout_s + 0.1, never);
	a.send(1, numbered(2, 10));
	CHECK(a.counts.lost == 2 && a.connections_out() == 1);
}

// a peer that starts listening after the first message to it (within connect_timeout_s): the connect tried again,
// the message not lost
TEST(peer_starts_late)
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	const RunPlan plan = plan_of({ pa, pb });
	std::vector<Msg> got;
	Endpoint a(plan, 0, lo, pa, loop, [](Msg &&) {});
	std::unique_ptr<Endpoint> b;
	a.start();
	const uint64_t t0 = device_ns();
	a.send(1, numbered(0, 10));
	CHECK(run_until(loop, 3, [&] {
		if (!b && since(t0) > 0.3) {
			b = std::make_unique<Endpoint>(plan, 1, lo, pb, loop, [&](Msg &&m) { got.push_back(std::move(m)); });
			b->start();
		}
		return got.size() == 1;
	}));
	CHECK(intact(got[0], 0, 10) && a.counts.lost == 0);
}

// the peer's process gone (its sockets closed): the connection reset, what it held lost, the next message lost,
// and the messages for connect_timeout_s after; then a new connection to the peer started again
TEST(reset)
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	const RunPlan plan = plan_of({ pa, pb });
	std::vector<Msg> got;
	auto deliver = [&](Msg &&m) { got.push_back(std::move(m)); };
	Endpoint a(plan, 0, lo, pa, loop, [](Msg &&) {});
	a.start();
	auto b = std::make_unique<Endpoint>(plan, 1, lo, pb, loop, deliver);
	b->start();
	a.send(1, numbered(0, 10));
	CHECK(run_until(loop, 3, [&] { return got.size() == 1; }));
	b.reset();
	CHECK(run_until(loop, 1, [&] { return a.connections_out() == 0; }));	// its end seen
	a.send(1, numbered(1, 10));
	CHECK(a.counts.lost == 1);
	a.send(1, numbered(2, 10));
	CHECK(a.counts.lost == 2);
	b = std::make_unique<Endpoint>(plan, 1, lo, pb, loop, deliver);
	b->start();
	run_until(loop, 0.5, never);
	a.send(1, numbered(3, 10));		// less than connect_timeout_s after the failure
	CHECK(a.counts.lost == 3 && a.connections_out() == 0);
	run_until(loop, connect_timeout_s - 0.4, never);
	a.send(1, numbered(4, 10));
	CHECK(run_until(loop, 3, [&] { return got.size() == 2; }));
	CHECK(intact(got[1], 4, 10) && a.counts.lost == 3);
}

// a peer that takes the connection and reads nothing: what waits for it is at most out_budget beyond its first
// message, the rest lost; the loop goes on
TEST(budget)
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	const RunPlan plan = plan_of({ pa, pb });
	const int lfd = listen_on(lo, pb);	// the kernel takes the connection; nobody reads
	Endpoint a(plan, 0, lo, pa, loop, [](Msg &&) {});
	a.start();
	const size_t mib = 1u << 20, whole = mib + sizeof(MsgHeader);
	for (int k = 0; k < 40; k++)
		a.send(1, numbered(k, mib));
	CHECK(a.counts.lost == 40 - Endpoint::out_budget / whole);	// what fits the budget waits; the rest is lost
	std::atomic<bool> posted{ false };
	std::thread t([&] {
		usleep(200000);
		loop.post([&] { posted = true; });
	});
	const bool came = run_until(loop, 2, [&] { return posted.load(); });
	t.join();
	CHECK(came);
	CHECK(a.connections_out() == 1);
	const int fd = accept4(lfd, nullptr, nullptr, SOCK_CLOEXEC);	// the connection the kernel took: what came to it
	int in = 0;
	CHECK(fd >= 0 && ioctl(fd, FIONREAD, &in) == 0 && in > 0);	// some written
	const uint64_t lost = a.counts.lost;
	for (int k = 0; k < 40; k++)
		a.send(1, numbered(k, mib));
	CHECK(a.counts.lost > lost);		// still bounded
	close(fd);
	close(lfd);
}

// Beyond out_budget, a message of at most out_small still goes to a peer with nothing waiting (a question or an
// answer, when values fill the budget); a larger one, or one more to that peer, is lost
TEST(out_small)
{
	Loop loop;
	const int pa = free_port(), pb = free_port(), pc = free_port();
	const RunPlan plan = plan_of({ pa, pb, pc });
	const int lb = listen_on(lo, pb), lc = listen_on(lo, pc);	// the kernel takes the connections; nobody reads
	Endpoint a(plan, 0, lo, pa, loop, [](Msg &&) {});
	a.start();
	const size_t hdr = sizeof(MsgHeader);
	a.send(1, numbered(0, Endpoint::out_budget - hdr - 100));	// alone: it goes
	CHECK(a.counts.lost == 0);
	a.send(2, numbered(1, Endpoint::out_small - hdr + 1));
	CHECK(a.counts.lost == 1);
	a.send(2, numbered(2, Endpoint::out_small - hdr));
	CHECK(a.counts.lost == 1);	// taken: a small one to a peer with nothing waiting
	a.send(2, numbered(3, 10));
	a.send(1, numbered(4, 10));
	CHECK(a.counts.lost == 3);
	close(lb);
	close(lc);
}

// A node's connections out are at most conn_max: one more ends the one idle longest, and nothing is lost (the
// next message to its peer makes a new one)
TEST(conns_out_capped)
{
	Loop loop;
	const size_t most = Endpoint::conn_max;
	Many m(loop, (int)most + 2);
	Endpoint &a = *m.e[0];
	for (int k = 1; k <= (int)most + 1; k++) {
		a.send(k, numbered(k, 10));
		CHECK(run_until(loop, 2, [&] { return m.got[k] == 1; }));
		CHECK(a.connections_out() <= most);
	}
	CHECK(a.connections_out() == most && a.counts.lost == 0 && a.counts.lost_at_cap == 0);
	a.send(1, numbered(1, 10));	// its connection was the one ended
	CHECK(run_until(loop, 2, [&] { return m.got[1] == 2; }));
	CHECK(a.connections_out() == most && a.counts.lost == 0);
}

// A node's connections in are at most conn_max: one more waits while the one in idle longest is asked to end. Its
// peer ends it, nothing lost, and takes it as a sign of nothing: its next message goes at once, on a new
// connection (a connection its peer ended without asking would lose it, as a peer's process gone)
TEST(conns_in_capped)
{
	Loop loop;
	const size_t most = Endpoint::conn_max;
	Many m(loop, (int)most + 2);
	Endpoint &a = *m.e[0];
	for (int k = 1; k <= (int)most + 1; k++) {
		m.e[k]->send(0, numbered(k, 10));
		CHECK(run_until(loop, 2, [&] { return m.got[0] == k; }));
		CHECK(a.connections_in() <= most);
	}
	CHECK(a.connections_in() == most);
	CHECK(run_until(loop, 1, [&] { return m.e[1]->connections_out() == 0; }));	// asked, it ended it
	CHECK(m.e[2]->connections_out() == 1);
	m.e[1]->send(0, numbered(1, 10));
	CHECK(run_until(loop, 2, [&] { return m.got[0] == (int)most + 2; }));
	CHECK(a.connections_in() <= most);
	for (int k = 1; k <= (int)most + 1; k++)
		CHECK(m.e[k]->counts.lost == 0);
}

// A UDP socket's buffers as the budget counts them (net.h, udp_bufs): a chunk's values in pieces of a datagram
// and the small datagrams, each charged datagram_charge; the kernel's count of a buffer is no more (twice what it
// is asked: the same, when the size may be forced), and a socket bound with them keeps that many pieces
TEST(udp_bufs)
{
	const Layout layout = block_layout(14, 16, 224, 3);	// a node a shard
	const Link link;
	const Settings set;
	// a partial sum a token, what a stage hands on, the head's input
	const UdpBuffers b = udp_bufs(layout, link, set, 8192, 32768, 8192);
	const int fetch = fetch_buf(link, set);	// a fetch's socket buffers (fetch.h)
	auto pieces = [&](size_t bytes) { return (int)((bytes + (size_t)link.datagram_max - 1) / (size_t)link.datagram_max); };
	const int input = pieces(8 * 32768), partial = pieces(8 * 8192), head = pieces(8192);	// 225, 57, 8 of 1168
	// in: a chunk's input, 8 x 32 KiB, in pieces of datagram_max; on a partner of the head, the 16 shards' of stage 0 its
	// best; the stage's 15 others' partial sums and the stage before's 16 of its handoff, a chunk's each; and the head's:
	// the other 15 partners' on the last stage, a datagram each (17 bests, 136 bytes), more than the head's input elsewhere
	CHECK(b.in == (input + 16 + (15 + 16) * partial + 15 + small_datagrams) * datagram_charge);
	// out: that to the next stage, and its partial sum of the handoff to each of its 16 shards (more than one of the
	// stage's own to each of 15)
	CHECK(b.out == (input + 16 * partial + small_datagrams) * datagram_charge);
	// one shard a stage: the last stage the partner of the 13 others, no other partner; the head's input elsewhere
	const UdpBuffers one = udp_bufs(block_layout(14, 1, 14, 3), link, set, 8192, 32768, 8192);
	CHECK(one.in == (input + 13 + head + small_datagrams) * datagram_charge);
	CHECK(one.out == (input + small_datagrams) * datagram_charge);
	// two stages of 70 shards: a partner gives the best of 70, 568 bytes, a datagram; the handoff's 70 partial sums
	CHECK(udp_bufs(block_layout(2, 70, 140, 1), link, set, 8192, 32768, 8192).in ==
	      (input + 70 + (69 + 70) * partial + 69 + small_datagrams) * datagram_charge);
	CHECK(udp_bufs(block_layout(1, 1, 1, 1), link, set, 8192, 32768, 8192).in == (input + small_datagrams) * datagram_charge);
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
		CHECK(bufs_over(big, fetch) == udp_bufs_short(big));
	}
	// the budget's check of the device's limits (bufs_over): the receive buffer and the send buffer against them, and
	// the TCP and fetch buffers; at the limits they fit
	UdpBuffers dev = b;
	dev.max = { b.in / 2, b.out / 2 };
	CHECK(bufs_over(dev, fetch).empty() && udp_bufs_short(dev).empty());
	dev.max.rmem = b.in / 2 - 1;
	CHECK(bufs_over(dev, fetch).find(std::format("receive buffer asks {} bytes, more than the device's net.core.rmem_max, {}", b.in / 2,
					      b.in / 2 - 1)) != std::string::npos);
	dev.max = { b.in / 2, b.out / 2 - 1 };
	CHECK(bufs_over(dev, fetch).find("send buffer") != std::string::npos);
	dev.max = { 1 << 30, tcp_buf - 1 };
	dev.out = 0;
	CHECK(bufs_over(dev, fetch).find("a TCP connection's send buffer") != std::string::npos);
	dev.max = { fetch - 1, 1 << 30 };
	dev.in = 0;
	CHECK(bufs_over(dev, fetch).find("a fetch's receive buffer") != std::string::npos);
}

// Messages larger than in_budget from several peers at once: read one at a time (the other readers wait for
// room, TCP holding their senders back), each whole
TEST(in_budget)
{
	Loop loop;
	Many m(loop, 4);
	std::vector<Msg> got;
	m.e[0].reset();		// a in its place, keeping what comes
	Endpoint a(m.plan, 0, lo, m.ports[0], loop, [&](Msg &&x) { got.push_back(std::move(x)); });
	a.start();
	const size_t big = Endpoint::in_budget + 12345;
	for (int k = 1; k <= 3; k++)
		m.e[k]->send(0, numbered(k, big));
	CHECK(run_until(loop, 10, [&] { return got.size() == 3; }));
	for (const Msg &x : got)
		CHECK(intact(x, (int)x.h.request_id, big));
}
