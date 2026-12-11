// simulate --check-net: the links that queue (NetConfig::queue) on messages sent by hand, no protocol
// running: a receiver's link down serves messages in the order they reach its switch, not in the order
// they were sent (X12); a connection still delivers in order.
#include <cstdio>

#include "simulation/simulation.h"

namespace {

struct Got {
	int to;
	uint32_t tag;
	uint64_t t;
};

// 8 nodes, two access switches (nodes 0 - 3, 4 - 7), the default links (100 Mbit, 0.2 ms), none started:
// only what is sent here goes
struct Bench {
	World w;
	std::vector<Got> got;
	Bench(double jitter) : w(ring_layout(1, 4, 8, 1, 4), net(jitter), FakeConfig{}, 1)
	{
		w.queue = decltype(w.queue)();
		for (auto &nd : w.nodes)
			nd.incarnation = 1;
		w.on_hand = [this](int to, const Msg &m) { got.push_back({ to, m.h.step, w.now }); };
	}
	static NetConfig net(double jitter)
	{
		NetConfig n;
		n.queue = true;
		n.jitter = jitter;
		return n;
	}
	void send(uint64_t t, int from, int to, uint32_t tag, size_t bytes, bool reliable)
	{
		w.at(t, [this, from, to, tag, bytes, reliable] {
			Msg m = make_msg(0, 1, tag, 0, 0);
			m.h.src = from;
			m.data.resize(bytes);
			w.send(from, to, std::move(m), reliable);
		});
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
		Bench n(0);
		n.send(0, 0, 1, 1, 1000000, reliable);
		n.send(0, 0, 2, 2, 100, reliable);
		n.send(1000000, 3, 2, 3, 100, reliable);
		n.w.run_until(2000000000ULL);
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
		Bench n(0.5);
		n.send(0, 0, 4, 1, 500000, true);
		n.send(0, 0, 4, 2, 100, true);
		n.send(0, 0, 4, 3, 100000, true);
		n.send(0, 0, 4, 4, 10, true);
		n.w.run_until(2000000000ULL);
		bool in_order = n.got.size() == 4;
		for (size_t i = 0; in_order && i < 4; i++)
			in_order = n.got[i].tag == i + 1 && (i == 0 || n.got[i].t >= n.got[i - 1].t);
		snprintf(buf, sizeof(buf), "a connection across the core, with jitter: its 4 messages in order (%zu delivered)", n.got.size());
		check(in_order, buf);
	}
	printf("the links that queue: %s\n", bad ? "NOT as predicted" : "as predicted");
	return bad ? 1 : 0;
}
