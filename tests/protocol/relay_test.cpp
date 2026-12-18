// Tests of whom an endpoint heard and how an answer goes back (protocol/relay.h).
#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace base;
using namespace protocol;

// What an endpoint heard from another and sent it (Contact, relay.h), at the edges of its times (a poll period 1 s,
// gone_ms 4 s): the other is there while heard from within gone_ms, and heard while heard from directly within two
// periods; a question to it also goes through others once it has not been heard from directly for two periods, or
// has not said for two periods that it hears this endpoint (direct_both_ways), and to one not there only every four
// periods. The nodes a question goes through are those there but the two, in the one order (protocol/order.h):
// those known to hear the one asked first, then those on a shard next to its shard, then round from where the
// asker starts for the one asked: a node's and a client's alike, each from its own start.
void test_link()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.direct_both_ways = true;
	const uint64_t gone = ms_ns(set.gone_ms), period = ms_ns(set.poll_ms);
	CHECK(gone == 4 * S && period == S);
	Contact l;
	CHECK(!l.there(set, 1 * S) && !l.hears(set, 1 * S));	// never heard from
	l.heard_from(10 * S, false, false);			// through others
	CHECK(l.heard == 10 * S && l.direct == 0 && !l.hears(set, 10 * S));
	CHECK(l.there(set, 10 * S + gone) && !l.there(set, 10 * S + gone + 1));
	// heard directly at 20 s: heard for two periods; a question goes through others too after them
	l.heard_from(20 * S, true, false);
	CHECK(l.hears(set, 20 * S + 2 * period) && !l.hears(set, 20 * S + 2 * period + 1));
	CHECK(!l.relay_due(set, 20 * S + 2 * period, 0, true) && l.relayed == 0);
	CHECK(l.relay_due(set, 20 * S + 2 * period + 1, 0, true) && l.relayed == 20 * S + 2 * period + 1);
	// never heard from: from when the asker started
	Contact never;
	CHECK(!never.relay_due(set, 30 * S + 2 * period, 30 * S, true) && never.relay_due(set, 30 * S + 2 * period + 1, 30 * S, true));
	// direct_both_ways: heard directly all along, and what was sent to it from 40 s on not said to be heard
	Contact p8;
	p8.heard_from(40 * S, true, false);
	p8.sent_to(40 * S);
	p8.sent_to(41 * S);
	p8.heard_from(41 * S, true, false);
	CHECK(p8.unheard == 40 * S && p8.hears(set, 42 * S));
	CHECK(!p8.relay_due(set, 40 * S + 2 * period, 0, true) && p8.relay_due(set, 40 * S + 2 * period + 1, 0, true));
	p8.heard_from(42 * S + 2, false, true);			// said through others: not taken
	CHECK(p8.unheard == 40 * S);
	p8.heard_from(42 * S + 3, true, true);
	CHECK(p8.unheard == 0 && !p8.relay_due(set, 42 * S + 4, 0, true));
	// not there (heard last at 50 s): through others, then only every four periods
	Contact away;
	away.heard_from(50 * S, true, false);
	const uint64_t t = 50 * S + gone + 1;
	CHECK(!away.there(set, t) && away.relay_due(set, t, 0, false) && away.relayed == t);
	CHECK(!away.relay_due(set, t + 4 * period - 1, 0, false) && away.relay_due(set, t + 4 * period, 0, false));
	CHECK(away.relay_due(set, t + 4 * period + 1, 0, true));	// one the asker takes to be there: each time

	// A question to node 3 at 10 s, through others: of those heard at 9 s (node 1), 7 s (4), 6 s (6: gone_ms ago)
	// and 10 s (7); not node 2 (heard at 5 s), node 5 (never) nor the asker (node 0 itself; the client heard
	// nothing of it). Nothing known of them (the node has them on no shard yet): round from the asker's start
	FakeIo io;
	Node n(lay, default_link, set, 0, io, io);
	n.start(1 * S, 1, lay.stores[0]);
	Cap net;
	Client c(lay, set, net, lay.N, client_start(set, 1, { 5, 5 }, 4));
	for (const auto &[x, h] : std::map<int, uint64_t>{ { 1, 9 * S }, { 2, 5 * S }, { 3, 10 * S }, { 4, 7 * S }, { 6, 6 * S }, { 7, 10 * S } }) {
		ProtocolTest::contact(ProtocolTest::contacts(n), x).heard = h;
		ProtocolTest::contact(c, x).heard = h;
	}
	ProtocolTest::now(c) = 10 * S;
	ProtocolTest::clock(n).event_at(c.now());
	auto round_from = [&](std::vector<int> v, int asker, int to, int most) {	// v round from asker's start for `to`
		const int r = (int)(order_start(asker, (uint64_t)to) % (uint64_t)lay.N);
		std::sort(v.begin(), v.end(), [&](int a, int b) { return (a - r + lay.N) % lay.N < (b - r + lay.N) % lay.N; });
		v.resize(std::min((int)v.size(), most));
		return v;
	};
	auto by_client = [&](int to) {
		net.out.clear();
		ProtocolTest::through_others(c, to, ProtocolTest::msg(c, K_PULL), false);
		std::vector<int> v;
		for (const auto &[x, m] : net.out)
			v.push_back(x);
		return v;
	};
	for (int most : { 2, 4, 6 }) {		// Settings::relays
		set.relays = most;
		const std::vector<int> by_node = ProtocolTest::transport(n).relays(3, most);
		CHECK(by_node == round_from({ 1, 4, 6, 7 }, 0, 3, most) && ProtocolTest::transport(n).relays(3, most) == by_node);
		const std::vector<int> cv = by_client(3);	// on the shards the layout gives: those next to shard 3 first
		CHECK((int)cv.size() == std::min(most, 4) && std::set<int>(cv.begin(), cv.end()).size() == cv.size());
		CHECK(std::all_of(cv.begin(), cv.end(), [](int x) { return x == 1 || x == 4 || x == 6 || x == 7; }));
	}
	// first the node known to hear node 3 (node 4 passed on a message from it at 10 s), then those on a shard
	// next to shard 3 (1, 6 and 7, on shards 1, 2 and 3), round from each asker's start
	for (int x = 1; x < lay.N; x++)
		ProtocolTest::directory(n).learn(x, lay.home(x), true, 1);
	ProtocolTest::contact(ProtocolTest::contacts(n), 3).heard_from(10 * S, false, false, 4);
	ProtocolTest::contact(c, 3).heard_from(10 * S, false, false, 4);
	for (int most : { 1, 2, 3, 4, 6 }) {
		set.relays = most;
		const std::vector<int> by_node = ProtocolTest::transport(n).relays(3, most), cv = by_client(3);
		std::vector<int> want_node{ 4 }, want_client{ 4 };
		for (int x : round_from({ 1, 6, 7 }, 0, 3, most - 1))
			want_node.push_back(x);
		for (int x : round_from({ 1, 6, 7 }, lay.N, 3, most - 1))
			want_client.push_back(x);
		CHECK(by_node == want_node && cv == want_client);
	}
	// one heard directly lately comes first, before the one known to hear node 3 (only a message straight from a
	// node says anything of the link to it); then the rest as before
	ProtocolTest::contact(ProtocolTest::contacts(n), 7).direct = 10 * S;
	CHECK(ProtocolTest::transport(n).relays(3, 2) == (std::vector<int>{ 7, 4 }));
	ProtocolTest::contact(ProtocolTest::contacts(n), 7).direct = 0;
	// the one that passed it on longer ago than gone_ms is not known to hear it
	ProtocolTest::clock(n).event_at(10 * S + 4 * S + 1);
	ProtocolTest::contact(ProtocolTest::contacts(n), 3).heard = n.clock().now();
	ProtocolTest::contact(ProtocolTest::contacts(n), 4).heard = ProtocolTest::contact(ProtocolTest::contacts(n), 1).heard = n.clock().now();
	CHECK(ProtocolTest::transport(n).relays(3, 1) == std::vector<int>{ 1 });	// node 4 (shard 0) is not next to shard 3
	// a node's question to a client (endpoint 8): the node that passed on a message from it within gone_ms first
	// (node 4); a client is on no shard, so then the others there (nodes 1 and 3) round from the node's start
	ProtocolTest::contact(ProtocolTest::contacts(n), 8).heard_from(n.clock().now(), false, false, 4);
	{
		std::vector<int> want{ 4 };
		for (int x : round_from({ 1, 3 }, 0, 8, 2))
			want.push_back(x);
		CHECK(ProtocolTest::transport(n).relays(8, 3) == want);
	}
	// a client also takes the nodes that said they heard from node 3 within gone_ms (ask_neighbours)
	set.relays = 1;
	ProtocolTest::contact(c, 3).through = -1;
	ProtocolTest::hearers(c, 3)[6] = 9 * S;
	ProtocolTest::hearers(c, 3)[1] = 5 * S;	// gone_ms before 10 s: not
	CHECK(by_client(3) == std::vector<int>{ 6 });
}

// How an answer goes (answer_way), a node's and a client's alike: back through the node that passed the question on;
// one to a question that came straight (or through the asker itself, or with relay off) straight, and through others too
// only with direct_both_ways, when the asker's contact says so, which is asked only then (asking counts as relaying)
void test_answer_way()
{
	Settings set;
	set.relay = true;
	set.direct_both_ways = false;
	int asked = 0;
	auto due = [&](bool says) {
		return [&asked, says](int) {
			asked++;
			return says;
		};
	};
	AnswerWay w = answer_way(ReturnPath{ 5, 2 }, set, due(true));
	CHECK(w.to == 2 && w.wrapped && !w.others && asked == 0);
	w = answer_way(ReturnPath{ 5, -1 }, set, due(true));
	CHECK(w.to == 5 && !w.wrapped && !w.others && asked == 0);
	w = answer_way(ReturnPath{ 5, 5 }, set, due(true));
	CHECK(w.to == 5 && !w.wrapped && asked == 0);
	set.direct_both_ways = true;
	w = answer_way(ReturnPath{ 5, -1 }, set, due(true));
	CHECK(w.to == 5 && !w.wrapped && w.others && asked == 1);
	w = answer_way(ReturnPath{ 5, -1 }, set, due(false));
	CHECK(w.to == 5 && !w.others && asked == 2);
	w = answer_way(ReturnPath{ 5, 2 }, set, due(true));
	CHECK(w.to == 2 && w.wrapped && !w.others && asked == 2);
	set.relay = false;	// relay off: straight back, even to a question that came through a node
	w = answer_way(ReturnPath{ 5, 2 }, set, due(true));
	CHECK(w.to == 5 && !w.wrapped && w.others && asked == 3);
}
