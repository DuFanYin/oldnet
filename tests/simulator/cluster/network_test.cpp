// Tests of the simulated network (simulator/cluster/network.h): the links, which queue, on messages sent by hand, no protocol
// running: a receiver's link down serves messages in the order they reach it, not in the order they were sent; a
// connection still delivers in order, its messages late for their lost segments as TCP repairs them; a value's pieces
// each at their own time, each lost on its own, at random or in runs; cuts, one way or both, and who reaches whom
// following them.
#include <cmath>
#include <cstdio>
#include <format>

#include "tests/simulator/harness.h"
#include "simulator/run.h"

using namespace protocol;

namespace simulator {

namespace {

struct Got {
	int to;
	uint32_t tag;
	uint64_t t;
};

// 8 nodes, the default links (20 Mbit up, 100 down, 20 ms one way), none started: only what is sent here goes
struct NetBench : EndpointProcesses {
	Layout layout = block_layout(1, 4, 8, 1);
	Settings set;
	EventQueue events;
	Network net;
	std::vector<Got> got;
	NetBench(double jitter_ms, double loss = 0, double burst = 1) : net(layout, set, config(jitter_ms, loss, burst), events, *this, 1) {}
	// every node's process there and running, in its first life, knowing no coordinator; what comes is taken
	bool alive(int) const override { return true; }
	bool running(int) const override { return true; }
	uint64_t life_of(int) const override { return 0; }
	bool started(int) const override { return true; }
	bool knows(int, int) const override { return false; }
	void learn(int, int) override {}
	void take(int to, Msg &&m) override { got.push_back({ to, m.h.request_id, events.now }); }
	void log(const std::string &) override {}
	void run_until(uint64_t t)
	{
		Event e;
		while (events.next(t, e))
			if (e.kind == EventKind::call)
				events.take(e.slot)();
			else
				net.handle(e);
		events.now = t;
	}
	static NetConfig config(double jitter_ms, double loss, double burst)
	{
		NetConfig n;
		n.jitter_ms = jitter_ms;
		n.loss = loss;
		n.burst = burst;
		return n;
	}
	void send(uint64_t t, int from, int to, uint32_t tag, size_t bytes, bool reliable)
	{
		events.at(t, [this, from, to, tag, bytes, reliable] {
			Msg m = make_msg(MsgKind{}, tag, 0, 0, 0);
			m.h.src = from;
			m.data.resize(bytes);
			net.send(from, to, std::move(m), reliable);
		});
	}
	// a value's pieces, tagged first, first + 1, ...: as the protocol sends them (NodeNetwork::datagrams_to)
	void pieces(uint64_t t, int from, int to, uint32_t first, int count, size_t bytes)
	{
		events.at(t, [this, from, to, first, count, bytes] {
			std::vector<Msg> ms;
			for (int i = 0; i < count; i++) {
				Msg m = make_msg(MsgKind{}, first + i, 0, 0, 0);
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

TEST(network)
{
	// Node 0 sends node 1 a megabyte (its link up busy 400 ms), then node 2 a small message (X): X gets to
	// node 2's link down after the megabyte has left. 1 ms later node 3 sends node 2 a small message (Y), which gets
	// there long before X (by 21 ms, or 61 with a connection's handshake): it must not wait for X. Datagrams, then
	// connections.
	for (int reliable = 0; reliable < 2; reliable++) {
		NetBench n(0);
		n.send(0, 0, 1, 1, 1000000, reliable);
		n.send(0, 0, 2, 2, 100, reliable);
		n.send(1000000, 3, 2, 3, 100, reliable);
		n.run_until(2000000000ULL);
		const Got *x = n.of(2), *y = n.of(3);
		const bool ok = x && y && y->t < x->t && y->t < 100000000ULL && x->t > 400000000ULL;
		CHECK(ok, std::format("{}: a message sent later that gets to the receiver's link down first goes first "
			 "(Y at {:.2f} ms, before X at {:.2f} ms; Y before 100 ms)", reliable ? "connections" : "datagrams",
			 y ? y->t / 1e6 : -1.0, x ? x->t / 1e6 : -1.0));
	}
	// A connection from node 0 to node 4, half a megabyte then a small message, with jitter: delivered in order, the
	// small one after the large one (store-and-forward of whole messages alone would let it pass)
	{
		NetBench n(10);
		n.send(0, 0, 4, 1, 500000, true);
		n.send(0, 0, 4, 2, 100, true);
		n.send(0, 0, 4, 3, 100000, true);
		n.send(0, 0, 4, 4, 10, true);
		n.run_until(2000000000ULL);
		bool in_order = n.got.size() == 4;
		for (size_t i = 0; in_order && i < 4; i++)
			in_order = n.got[i].tag == i + 1 && (i == 0 || n.got[i].t >= n.got[i - 1].t);
		CHECK(in_order, std::format("a connection, with jitter: its 4 messages in order ({} delivered)", n.got.size()));
	}
	// A value of 100 pieces of 1200 bytes, node 0 to node 1: each a packet, leaving the link up after the one before
	// (its header and 1200 bytes at 20 Mbit/s), 20 ms across, through the link down (at 100 Mbit/s) as it comes: the
	// first at a packet up, 20 ms and a packet down, the last 99 packets up later; each at its own time
	{
		NetBench n(0);
		n.pieces(0, 0, 1, 1, 100, 1200);
		n.run_until(2000000000ULL);
		size_t times = 0;
		const bool order = n.in_order(&times);
		const double bits = (sizeof(MsgHeader) + 1200) * 8.0, up = bits / 20e3, down = bits / 100e3;	// ms
		const double first = n.got.empty() ? -1 : n.got.front().t / 1e6, last = n.got.empty() ? -1 : n.got.back().t / 1e6;
		const double want_first = up + 20 + down, want_last = 100 * up + 20 + down;
		CHECK(n.got.size() == 100 && order && times == 100 && std::abs(first - want_first) < 0.01 && std::abs(last - want_last) < 0.01,
		      std::format("a value's 100 pieces: all in order, each at its own time, the first at {:.3f} ms, the last at {:.3f} ms "
			 "({} delivered, {}, at {} times, first {:.3f} ms, last {:.3f} ms)", want_first, want_last, n.got.size(),
			 order ? "in order" : "NOT in order", times, first, last));
	}
	// 2000 pieces with 5% of IP packets lost: each piece (one packet) lost on its own; in runs of 8 on average (Gilbert's
	// model), as many lost, but together
	for (const double burst : { 1.0, 8.0 }) {
		NetBench n(0, 0.05, burst);
		n.pieces(0, 0, 1, 1, 2000, 1200);
		n.run_until(10000000000ULL);
		size_t times = 0;
		const bool order = n.in_order(&times);
		std::vector<bool> came(2001);
		for (const Got &g : n.got)
			came[g.tag] = true;
		int runs = 0, lost = 0;		// the runs of pieces lost one after another, and the pieces
		for (int i = 1; i <= 2000; i++) {
			lost += !came[i];
			runs += !came[i] && (i == 1 || came[i - 1]);
		}
		const double run = runs ? (double)lost / runs : 0;
		const bool many = burst > 1 ? n.got.size() >= 1750 && n.got.size() <= 1990 && run > 4 : n.got.size() >= 1860 && n.got.size() <= 1940 && run < 1.5;
		CHECK(many && order && times == n.got.size(), std::format("2000 pieces, 5% of packets lost in runs of {}: {} delivered, in order, each at its own time, lost "
			 "runs of {} on average ({} delivered, {}, at {} times, runs of {:.2f})", burst,
			 burst > 1 ? "1750 - 1990" : "1860 - 1940", burst > 1 ? "more than 4" : "less than 1.5", n.got.size(),
			 order ? "in order" : "NOT in order", times, run));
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
		CHECK(third == rtt - 4 * seg && last == rto && twice == 3 * rto && none == 0 && first3 == rto - 2 * seg &&
			      fast_twice == 3 * seg + rtt + rto - 9 * seg, std::format("TCP's repair: of 10 segments the third lost late by a round trip less 4 segments "
			 "({:.3f} ms), the last by the timeout ({:.3f}), the last twice by 3 timeouts ({:.3f}), none 0 ({:.3f}); of 3 the "
			 "first by the timeout less 2 segments ({:.3f}); of 10 the first twice by 3 segments, a round trip and the "
			 "timeout less 9 segments ({:.3f})", third / 1e6, last / 1e6, twice / 1e6, none / 1e6, first3 / 1e6, fast_twice / 1e6));
	}
	// 200 messages of 20 segments over a connection from node 0 to node 1, with and without 5% of packets lost,
	// one a second, then 15 ms apart (each 11.6 ms of the link up): each late by its repair (a round trip, 40 ms, at
	// most when three later segments come; the timeout, 200 ms, else), all delivered in order; 15 ms apart, those behind
	// one being repaired wait for it (head of line)
	for (const uint64_t apart : { 1000000000ULL, 15000000ULL }) {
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
			mid += late > 45000000 && late < 195000000;
			held += i && n.got[i].t == n.got[i - 1].t && late >= 150000000;
		}
		if (apart == 1000000000ULL) {
			CHECK(n.got.size() == 200 && order && slow >= 20 && slow <= 52 && mid == 0, std::format("200 messages of 20 segments, a second apart, 5% of packets lost: all in order, "
				 "20 - 52 late by 195 ms or more, none late by 45 - 195 ms ({} delivered, {}, {} late by 195 ms "
				 "or more, {} by 45 - 195 ms)", n.got.size(), order ? "in order" : "NOT in order", slow, mid));
		} else {
			CHECK(n.got.size() == 200 && order && held > 0, std::format("200 messages of 20 segments, 15 ms apart, 5% of packets lost: all in order, "
				 "some held behind one being repaired, delivered with it 150 ms late or more ({} delivered, {}, "
				 "{} held)", n.got.size(), order ? "in order" : "NOT in order", held));
		}
	}
	// Cuts: node 0 cut from node 1 one way, a datagram each way: 1 to 0 comes, 0 to 1 does not. Node 0 cut from the rest:
	// it reaches nobody, and who reaches whom follows (the sets kept are made again); healed, it reaches all again
	{
		NetBench n(0);
		const int one = n.net.add_cut({ 0 }, { 1 }, true);
		n.send(0, 0, 1, 1, 100, false);
		n.send(0, 1, 0, 2, 100, false);
		n.run_until(1000000000ULL);
		const bool oneway = !n.of(1) && n.of(2) && !n.net.reachable(0, 1) && n.net.reachable(1, 0);
		n.net.remove_cut(one);
		const bool before = n.net.reach(0, 5);
		const int all = n.net.add_cut({ 0 }, {});
		bool none = true;
		for (int x = 1; x < 8; x++)
			none = none && !n.net.reach(0, x) && !n.net.reach(x, 0);
		n.net.remove_cut(all);
		const bool after = n.net.reach(0, 5) && n.net.reach(5, 0);
		CHECK(oneway && before && none && after, std::format("cuts: one way, 1 to 0 comes and 0 to 1 does not ({}); cut from the rest, "
			 "node 0 reaches nobody ({}), and all again once healed ({}, {})", oneway, none, before, after));
	}
}

}	// namespace simulator
