// simulate --check-net: the links, which queue, on messages sent by hand, no protocol
// running: a receiver's link down serves messages in the order they reach its switch, not in the order
// they were sent; a connection still delivers in order, its messages late for their lost segments as TCP
// repairs them; a value's pieces go in bundles, each piece lost on its own.
#include <cstdio>

#include "simulator/runs/simulate.h"

using namespace base;
using namespace protocol;

namespace simulator {

namespace {

struct Got {
	int to;
	uint32_t tag;
	uint64_t t;
};

// 8 nodes, two domains (access switches: nodes 0 - 3, 4 - 7), the default links (100 Mbit, 0.2 ms), none started:
// only what is sent here goes
struct NetBench : EndpointProcesses {
	Layout lay = ring_layout(1, 4, 8, 1, 4);
	Settings set;
	Scheduler scheduler;
	FakeNetwork net;
	std::vector<Got> got;
	NetBench(double jitter, double loss = 0) : net(lay, set, config(jitter, loss), scheduler, *this, 1) {}
	// every node's process there and running, in its first life, knowing no client; what comes is taken
	bool alive(int) const override { return true; }
	bool running(int) const override { return true; }
	uint64_t life_of(int) const override { return 0; }
	bool there(int) const override { return true; }
	bool knows(int, int) const override { return false; }
	void learn(int, int) override {}
	void take(int to, Msg &&m) override { got.push_back({ to, m.h.req_id, scheduler.now }); }
	void log(const std::string &) override {}
	void run_until(uint64_t t)
	{
		while (scheduler.step(t)) {
		}
		scheduler.now = t;
	}
	static NetConfig config(double jitter, double loss)
	{
		NetConfig n;
		n.jitter = jitter;
		n.loss = loss;
		return n;
	}
	void send(uint64_t t, int from, int to, uint32_t tag, size_t bytes, bool reliable)
	{
		scheduler.at(t, [this, from, to, tag, bytes, reliable] {
			Msg m = make_msg(0, tag, 0, 0, 0);
			m.h.src = from;
			m.data.resize(bytes);
			net.send(from, to, std::move(m), reliable);
		});
	}
	// a value's pieces, tagged first, first + 1, ...: as the protocol sends them (NodeNetwork::datagrams_to)
	void pieces(uint64_t t, int from, int to, uint32_t first, int count, size_t bytes)
	{
		scheduler.at(t, [this, from, to, first, count, bytes] {
			std::vector<Msg> ms;
			for (int i = 0; i < count; i++) {
				Msg m = make_msg(0, first + i, 0, 0, 0);
				m.h.src = from;
				m.data.resize(bytes);
				ms.push_back(std::move(m));
			}
			net.send_datagrams(from, to, std::move(ms));
		});
	}
	// delivered in the order sent; and at how many times
	bool in_order(size_t *times) const
	{
		*times = 0;
		for (size_t i = 0; i < got.size(); i++) {
			if (i && (got[i].tag <= got[i - 1].tag || got[i].t < got[i - 1].t))
				return false;
			*times += !i || got[i].t != got[i - 1].t;
		}
		return true;
	}
	const Got *of(uint32_t tag) const
	{
		for (const Got &g : got)
			if (g.tag == tag)
				return &g;
		return nullptr;
	}
};

}	// namespace

int check_net()
{
	int bad = 0;
	auto check = [&](bool ok, const std::string &what) {
		printf("%s %s\n", ok ? "  as predicted:" : "  NOT AS PREDICTED:", what.c_str());
		bad += !ok;
	};
	char buf[400];
	// Node 0 sends node 1 a megabyte (its link up busy 80 ms), then node 2 a small message (X): X gets to
	// node 2's switch after the megabyte. 1 ms later node 3 sends node 2 a small message (Y), which gets
	// there 80 ms before X: it must not wait for X. Datagrams, then connections.
	for (int reliable = 0; reliable < 2; reliable++) {
		NetBench n(0);
		n.send(0, 0, 1, 1, 1000000, reliable);
		n.send(0, 0, 2, 2, 100, reliable);
		n.send(1000000, 3, 2, 3, 100, reliable);
		n.run_until(2000000000ULL);
		const Got *x = n.of(2), *y = n.of(3);
		const bool ok = x && y && y->t < x->t && y->t < 5000000ULL && x->t > 80000000ULL;
		snprintf(buf, sizeof(buf), "%s: a message sent later that gets to the receiver's switch first goes first "
			 "(Y at %.2f ms, before X at %.2f ms; Y before 5 ms)", reliable ? "connections" : "datagrams",
			 y ? y->t / 1e6 : -1.0, x ? x->t / 1e6 : -1.0);
		check(ok, buf);
	}
	// A connection across the core (node 0 to node 4), half a megabyte then a small message, with jitter:
	// delivered in order, the small one after the large one (the core's store-and-forward of whole
	// messages alone would let it pass)
	{
		NetBench n(0.5);
		n.send(0, 0, 4, 1, 500000, true);
		n.send(0, 0, 4, 2, 100, true);
		n.send(0, 0, 4, 3, 100000, true);
		n.send(0, 0, 4, 4, 10, true);
		n.run_until(2000000000ULL);
		bool in_order = n.got.size() == 4;
		for (size_t i = 0; in_order && i < 4; i++)
			in_order = n.got[i].tag == i + 1 && (i == 0 || n.got[i].t >= n.got[i - 1].t);
		snprintf(buf, sizeof(buf), "a connection across the core, with jitter: its 4 messages in order (%zu delivered)", n.got.size());
		check(in_order, buf);
	}
	// A value of 100 pieces of 1200 bytes, node 0 to node 1: two bundles of 50, each through the network as one
	// (63 KB, 5.06 ms a link of 100 Mbit, and two links' delay), the second behind the first
	{
		NetBench n(0);
		n.pieces(0, 0, 1, 1, 100, 1200);
		n.run_until(2000000000ULL);
		size_t times = 0;
		const bool order = n.in_order(&times);
		const double first = n.got.empty() ? -1 : n.got.front().t / 1e6, last = n.got.empty() ? -1 : n.got.back().t / 1e6;
		snprintf(buf, sizeof(buf), "a value's 100 pieces: all in order, in two bundles, the first at 10 - 11 ms, the last at "
			 "15 - 17 ms (%zu delivered, %s, at %zu times, first %.2f ms, last %.2f ms)", n.got.size(),
			 order ? "in order" : "NOT in order", times, first, last);
		check(n.got.size() == 100 && order && times == 2 && first > 10 && first < 11 && last > 15 && last < 17, buf);
	}
	// 2000 pieces with 5% of IP packets lost: each piece (one packet) lost on its own, a bundle not lost whole
	{
		NetBench n(0, 0.05);
		n.pieces(0, 0, 1, 1, 2000, 1200);
		n.run_until(5000000000ULL);
		size_t times = 0;
		const bool order = n.in_order(&times);
		snprintf(buf, sizeof(buf), "2000 pieces, 5%% of packets lost: 1860 - 1940 delivered, in order, at 40 times "
			 "(%zu delivered, %s, at %zu times)", n.got.size(), order ? "in order" : "NOT in order", times);
		check(n.got.size() >= 1860 && n.got.size() <= 1940 && order && times == 40, buf);
	}
	// A connection's message under loss, the function itself: segments 120 us apart, a round trip of 0.8 ms,
	// the timeout 200 ms
	{
		const uint64_t seg = 120000, rtt = 800000, rto = 200000000;
		auto late = [&](int n, std::vector<std::pair<int, int>> lost) {
			std::vector<int> l(n);
			for (auto [s, k] : lost)
				l[s] = k;
			return tcp_late(l, seg, rtt, rto);
		};
		const uint64_t third = late(10, { { 2, 1 } }), last = late(10, { { 9, 1 } }), twice = late(10, { { 9, 2 } }),
			       none = late(10, {}), first3 = late(3, { { 0, 1 } }), fast_twice = late(10, { { 0, 2 } });
		snprintf(buf, sizeof(buf), "TCP's repair: of 10 segments the third lost late by a round trip less 4 segments "
			 "(%.3f ms), the last by the timeout (%.3f), the last twice by 3 timeouts (%.3f), none 0 (%.3f); of 3 the "
			 "first by the timeout less 2 segments (%.3f); of 10 the first twice by 3 segments, a round trip and the "
			 "timeout less 9 segments (%.3f)", third / 1e6, last / 1e6, twice / 1e6, none / 1e6, first3 / 1e6, fast_twice / 1e6);
		check(third == rtt - 4 * seg && last == rto && twice == 3 * rto && none == 0 && first3 == rto - 2 * seg &&
			      fast_twice == 3 * seg + rtt + rto - 9 * seg, buf);
	}
	// 200 messages of 20 segments over a connection from node 0 to node 1, with and without 5% of packets lost,
	// one a second, then 5 ms apart: each late by its repair, all delivered in order; 5 ms apart, those behind
	// one being repaired wait for it (head of line)
	for (const uint64_t apart : { 1000000000ULL, 5000000ULL }) {
		const size_t bytes = 20 * 1448 - sizeof(MsgHeader) - 100;
		NetBench n0(0), n(0, 0.05);
		for (NetBench *b : { &n0, &n }) {
			for (uint32_t i = 0; i < 200; i++)
				b->send(i * apart, 0, 1, i + 1, bytes, true);
			b->run_until(200 * apart + 5000000000ULL);
		}
		size_t times = 0, slow = 0, mid = 0, held = 0;
		const bool order = n.in_order(&times) && n0.got.size() == 200;
		for (size_t i = 0; order && i < n.got.size() && i < n0.got.size(); i++) {
			const uint64_t late = n.got[i].t - n0.got[i].t;
			slow += late >= 195000000;
			mid += late > 5000000 && late < 195000000;
			held += i && n.got[i].t == n.got[i - 1].t && late >= 150000000;
		}
		if (apart == 1000000000ULL) {
			snprintf(buf, sizeof(buf), "200 messages of 20 segments, a second apart, 5%% of packets lost: all in order, "
				 "20 - 52 late by 195 ms or more, none late by 5 - 195 ms (%zu delivered, %s, %zu late by 195 ms "
				 "or more, %zu by 5 - 195 ms)", n.got.size(), order ? "in order" : "NOT in order", slow, mid);
			check(n.got.size() == 200 && order && slow >= 20 && slow <= 52 && mid == 0, buf);
		} else {
			snprintf(buf, sizeof(buf), "200 messages of 20 segments, 5 ms apart, 5%% of packets lost: all in order, "
				 "some held behind one being repaired, delivered with it 150 ms late or more (%zu delivered, %s, "
				 "%zu held)", n.got.size(), order ? "in order" : "NOT in order", held);
			check(n.got.size() == 200 && order && held > 0, buf);
		}
	}
	printf("the links: %s\n", bad ? "NOT as predicted" : "as predicted");
	return bad ? 1 : 0;
}

}	// namespace simulator
