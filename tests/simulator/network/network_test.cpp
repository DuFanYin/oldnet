// Tests of the simulated network (simulator/network/network.h): the links, which queue, on datagrams sent by hand, no protocol
// running: a receiver's link down serves datagrams in the order they reach it, not in the order they were sent; a value's
// pieces each at their own time, each lost on its own; packets lost in stretches of time, as long for a node that seldom
// sends as for one that always does; datagrams doubled, and late; cuts, one way or both, and who reaches whom following
// them.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>

#include "tests/simulator/harness.h"
#include "simulator/run/build.h"
#include "simulator/run/run.h"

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
	EventQueue events;
	Network net;
	std::vector<Got> got;
	explicit NetBench(double jitter_ms, double loss = 0, double burst_ms = 0) : NetBench(config(jitter_ms, loss, burst_ms)) {}
	explicit NetBench(const NetConfig &c) : net(layout, c, events, *this, 1) {}
	// every node's process there and running; what comes is taken, by the tag in its first bytes
	bool alive(int) const override { return true; }
	bool running(int) const override { return true; }
	bool started(int) const override { return true; }
	bool knows(int, int) const override { return false; }
	void learn(int, int) override {}
	void take(int to, int, std::vector<char> &&d) override { got.push_back({ to, tag_of(d), events.now }); }
	void failed(int, const std::string &) override {}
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
	static NetConfig config(double jitter_ms, double loss, double burst_ms)
	{
		NetConfig n;
		n.jitter_ms = jitter_ms;
		n.loss = loss;
		n.burst_ms = burst_ms;
		return n;
	}
	static std::vector<char> tagged(uint32_t tag, size_t bytes)
	{
		std::vector<char> d(std::max(bytes, sizeof tag));
		std::memcpy(d.data(), &tag, sizeof tag);
		return d;
	}
	static uint32_t tag_of(const std::vector<char> &d)
	{
		uint32_t tag = 0;
		std::memcpy(&tag, d.data(), std::min(d.size(), sizeof tag));
		return tag;
	}
	void send(uint64_t t, int from, int to, uint32_t tag, size_t bytes)
	{
		events.at(t, [this, from, to, tag, bytes] { net.send(from, to, tagged(tag, bytes)); });
	}
	// a value's pieces, tagged first, first + 1, ...: a datagram each, all handed to the link up at once
	void pieces(uint64_t t, int from, int to, uint32_t first, int count, size_t bytes)
	{
		events.at(t, [this, from, to, first, count, bytes] {
			for (int i = 0; i < count; i++)
				net.send(from, to, tagged(first + (uint32_t)i, bytes));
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
	// of the datagrams tagged first, first + 1, ...: those lost, and in how many runs, one after another
	struct Lost {
		int lost = 0, runs = 0, longest = 0;
	};
	Lost lost(uint32_t first, uint32_t count) const
	{
		std::vector<bool> came(count);
		for (const Got &g : got)
			if (g.tag >= first && g.tag - first < count)
				came[g.tag - first] = true;
		Lost l;
		for (int run = 0; const bool c : came) {
			run = c ? 0 : run + 1;
			l.lost += !c;
			l.runs += run == 1;
			l.longest = std::max(l.longest, run);
		}
		return l;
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
	// there long before X (by 21 ms): it must not wait for X
	{
		NetBench n(0);
		n.send(0, 0, 1, 1, 1000000);
		n.send(0, 0, 2, 2, 100);
		n.send(1000000, 3, 2, 3, 100);
		n.run_until(2000000000ULL);
		const Got *x = n.of(2), *y = n.of(3);
		const bool ok = x && y && y->t < x->t && y->t < 100000000ULL && x->t > 400000000ULL;
		CHECK(ok, std::format("a message sent later that gets to the receiver's link down first goes first "
			 "(Y at {:.2f} ms, before X at {:.2f} ms; Y before 100 ms)", y ? y->t / 1e6 : -1.0, x ? x->t / 1e6 : -1.0));
	}
	// A value of 100 pieces of 1200 bytes, node 0 to node 1: each a packet, leaving the link up after the one before
	// (its IP and UDP headers and 1200 bytes at 20 Mbit/s), 20 ms across, through the link down (at 100 Mbit/s) as it comes: the
	// first at a packet up, 20 ms and a packet down, the last 99 packets up later; each at its own time
	{
		NetBench n(0);
		n.pieces(0, 0, 1, 1, 100, 1200);
		n.run_until(2000000000ULL);
		size_t times = 0;
		const bool order = n.in_order(&times);
		const double bits = (1200.0 + device::ip_udp_header_bytes) * 8.0, up = bits / 20e3, down = bits / 100e3;	// ms
		const double first = n.got.empty() ? -1 : n.got.front().t / 1e6, last = n.got.empty() ? -1 : n.got.back().t / 1e6;
		const double want_first = up + 20 + down, want_last = 100 * up + 20 + down;
		CHECK(n.got.size() == 100 && order && times == 100 && std::abs(first - want_first) < 0.01 && std::abs(last - want_last) < 0.01,
		      std::format("a value's 100 pieces: all in order, each at its own time, the first at {:.3f} ms, the last at {:.3f} ms "
			 "({} delivered, {}, at {} times, first {:.3f} ms, last {:.3f} ms)", want_first, want_last, n.got.size(),
			 order ? "in order" : "NOT in order", times, first, last));
	}
	// 2000 pieces with 5% of IP packets lost: each piece (one packet) lost on its own
	{
		NetBench n(0, 0.05);
		n.pieces(0, 0, 1, 1, 2000, 1200);
		n.run_until(10000000000ULL);
		size_t times = 0;
		const bool order = n.in_order(&times);
		const NetBench::Lost l = n.lost(1, 2000);
		const double run = l.runs ? (double)l.lost / l.runs : 0;
		CHECK(l.lost >= 60 && l.lost <= 140 && run < 1.5 && order && times == n.got.size(),
		      std::format("2000 pieces, 5% of packets lost, each alone: 60 - 140 lost, in runs of less than 1.5 on average, the rest in order, each "
				  "at its own time ({} lost, in runs of {:.2f}, {}, at {} times)", l.lost, run, order ? "in order" : "NOT in order", times));
	}
	// 5% lost in stretches of 100 ms on average. Node 0 sends every 2 ms for 600 s: as many lost, in runs of 50. Node 2 sends
	// once a second: as many lost too, each alone, a stretch over before it sends again
	{
		NetBench n(0, 0.05, 100);
		for (uint32_t i = 0; i < 300000; i++)
			n.send(i * 2000000ULL, 0, 1, 1 + i, 100);
		for (uint32_t i = 0; i < 6000; i++)
			n.send(i * 1000000000ULL, 2, 3, 1000001 + i, 100);
		n.run_until(6001000000000ULL);
		const NetBench::Lost busy = n.lost(1, 300000), seldom = n.lost(1000001, 6000);
		const double share = busy.lost / 300000.0, ms = busy.runs ? 2.0 * busy.lost / busy.runs : 0, alone = seldom.lost / 6000.0;
		CHECK(share > 0.038 && share < 0.062 && ms > 80 && ms < 120, std::format("a node that always sends: {:.3f} lost, {:.0f} ms at a time", share, ms));
		CHECK(alone > 0.038 && alone < 0.062 && seldom.longest <= 3,
		      std::format("a node that sends once a second: {:.3f} lost, {} one after another at the most", alone, seldom.longest));
	}
	// 2000 datagrams, 10 ms apart, one in ten to be doubled: every one comes, some twice, the second time later by less than
	// the way takes (21 ms). One in ten late: every one comes once, those late by up to 5 s, past others sent after them
	{
		NetConfig doubled = NetBench::config(0, 0, 0), late = doubled;
		doubled.dup = 0.1;
		late.late = 0.1;
		NetBench twice(doubled), behind(late);
		for (uint32_t i = 0; i < 2000; i++)
			for (NetBench *n : { &twice, &behind })
				n->send(i * 10000000ULL, 0, 1, 1 + i, 100);
		twice.run_until(30000000000ULL);
		behind.run_until(30000000000ULL);
		const uint64_t way = twice.net.latency(100);
		std::vector<std::vector<uint64_t>> came(2000);
		for (const Got &g : twice.got)
			came[g.tag - 1].push_back(g.t - (g.tag - 1) * 10000000ULL);
		size_t again = 0;
		for (const std::vector<uint64_t> &c : came) {
			CHECK((c.size() == 1 || c.size() == 2) && c[0] == way && c.back() <= 2 * way + 1);
			again += c.size() == 2;
		}
		CHECK(again > 150 && again < 250 && again == twice.net.twice, std::format("{} of 2000 came twice, {} counted", again, twice.net.twice));
		size_t held = 0;
		uint64_t most = 0;
		for (const Got &g : behind.got) {
			const uint64_t took = g.t - (g.tag - 1) * 10000000ULL;
			held += took > way;
			most = std::max(most, took - way);
		}
		size_t times = 0;
		CHECK(behind.got.size() == 2000 && behind.lost(1, 2000).lost == 0 && held > 150 && held < 250 && !behind.in_order(&times) && most > 4000000000ULL && most <= 5000000000ULL,
		      std::format("{} came, {} of them late, by {:.2f} s at the most", behind.got.size(), held, most / 1e9));
	}
	// Cuts: node 0 cut from node 1 one way, a datagram each way: 1 to 0 comes, 0 to 1 does not. Node 0 cut from the rest:
	// it reaches nobody; healed, it reaches all again
	{
		NetBench n(0);
		const int one = n.net.add_cut({ 0 }, { 1 }, true);
		n.send(0, 0, 1, 1, 100);
		n.send(0, 1, 0, 2, 100);
		n.run_until(1000000000ULL);
		const bool oneway = !n.of(1) && n.of(2) && !n.net.reachable(0, 1) && n.net.reachable(1, 0);
		n.net.remove_cut(one);
		const bool before = n.net.reachable(0, 5) && n.net.reachable(5, 0);
		const int all = n.net.add_cut({ 0 }, {});
		bool none = true;
		for (int x = 1; x < 8; x++)
			none = none && !n.net.reachable(0, x) && !n.net.reachable(x, 0);
		n.net.remove_cut(all);
		const bool after = n.net.reachable(0, 5) && n.net.reachable(5, 0);
		CHECK(oneway && before && none && after, std::format("cuts: one way, 1 to 0 comes and 0 to 1 does not ({}); cut from the rest, "
			 "node 0 reaches nobody ({}), and all again once healed ({}, {})", oneway, none, before, after));
	}
}

}	// namespace simulator
