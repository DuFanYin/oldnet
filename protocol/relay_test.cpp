// The protocol's tests (protocol/test_main.cpp): the relay feature, a node's and a client's.
#include "protocol/order.h"
#include "protocol/test_harness.h"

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

// A node asks a node through others when it has not heard from it directly for two poll periods; what others
// passed on from it does not count (it says the other hears them, not that it hears this node). One not heard
// from at all for gone_ms is asked through others every four periods only.
void test_relay_direct()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	auto from = [&](uint64_t t, int x, int via) {	// node x hears this node (HEARD)
		NodeRecord r;
		r.shard = lay.home(x);
		r.ready = true;
		Msg m = record_msg(r, x, 0);
		m.h.flags |= HEARD;
		if (via >= 0) {
			Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
			w.h.src = via;
			w.h.pos = 4;
			w.data = pack_inner(m);
			n.message(t, std::move(w));
		} else
			n.message(t, std::move(m));
	};
	auto relayed = [&](uint64_t t) {	// asks node 1 at t: sent through others too?
		io.out.clear();
		ProtocolTest::clock(n).event_at(t);
		Msg q = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		q.data = pack_names({ ValueName{ V_PARTIAL, 0, 1, 3 } });
		ProtocolTest::transport(n).ask_to(1, std::move(q));
		bool through = false, straight = false;
		for (const auto &[to, m] : io.out) {
			through = through || (m.h.type == K_RELAY && m.h.pos == 1 && (to == 2 || to == 3));
			straight = straight || (m.h.type == K_PULL && to == 1);
		}
		CHECK(straight);
		return through;
	};
	// nodes 1, 2, 3 heard directly at 2 s; then 2 and 3 every second, 1 only through 2
	for (int x : { 1, 2, 3 })
		from(2 * S, x, -1);
	for (uint64_t t = 3; t <= 6; t++) {
		from(t * S, 2, -1);
		from(t * S, 3, -1);
		from(t * S + 1, 1, 2);
	}
	CHECK(n.contacts().there(1, n.clock().now()) && n.contacts().of(1).heard == 6 * S + 1);
	CHECK(!relayed(3 * S + 2));			// heard directly a period ago
	CHECK(relayed(6 * S + 2));			// directly four periods ago, through 2 since
	// nothing at all from node 1 after 6 s
	std::vector<bool> got;
	for (uint64_t t = 7; t <= 16; t++) {
		from(t * S, 2, -1);
		from(t * S, 3, -1);
		got.push_back(relayed(t * S + 2));
	}
	CHECK(!n.contacts().there(1, n.clock().now()));
	// there until 10 s (heard 6 s, gone_ms 4 s): through others at 7, 8, 9; then four periods
	// after the last time, at 13
	CHECK(got == (std::vector<bool>{ true, true, true, false, false, false, true, false, false, false }));
}

// A question to a client goes through others as one to a node does. A node that hears a client only
// through other nodes asks it through others too (a node of stage 0 cut from the client pulls the
// request); a client not heard of for Settings::expire_s is forgotten.
void test_relay_client()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	const int cl = lay.N;	// the client
	auto poll = [&](uint64_t t, int via) {	// a poll from the client, directly or through `via`
		Msg m = make_msg((uint16_t)K_POLL, 1, 0, -1, 0);
		m.h.src = cl;
		if (via >= 0) {
			Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
			w.h.src = via;
			w.h.pos = 4;
			w.data = pack_inner(m);
			n.message(t, std::move(w));
		} else
			n.message(t, std::move(m));
	};
	auto node = [&](uint64_t t, int x) {
		NodeRecord r;
		r.shard = lay.home(x);
		r.ready = true;
		n.message(t, record_msg(r, x, 0));
	};
	auto relayed = [&](uint64_t t) {	// asks the client for the request at t: through others too?
		io.out.clear();
		ProtocolTest::clock(n).event_at(t);
		Msg q = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		q.data = pack_names({ ValueName{ V_REQ, 0, 0, 0 } });
		ProtocolTest::transport(n).ask_to(cl, std::move(q));
		bool through = false, straight = false;
		for (const auto &[to, m] : io.out) {
			through = through || (m.h.type == K_RELAY && m.h.pos == cl && (to == 2 || to == 3));
			straight = straight || (m.h.type == K_PULL && to == cl);
		}
		CHECK(straight);
		return through;
	};
	// nodes 2 and 3 heard directly every second; the client directly at 2 s, then only through node 2
	poll(2 * S, -1);
	for (uint64_t t = 2; t <= 6; t++) {
		node(t * S, 2);
		node(t * S, 3);
		if (t > 2)
			poll(t * S + 1, 2);
	}
	CHECK(n.contacts().others().count(cl) && n.contacts().of(cl).direct == 2 * S && n.contacts().of(cl).heard == 6 * S + 1);
	CHECK(!relayed(3 * S + 2));	// heard directly a period ago
	CHECK(relayed(6 * S + 2));	// directly four periods ago, through 2 since
	// heard directly again: directly only
	poll(7 * S, -1);
	CHECK(!relayed(7 * S + 2));
	// not heard of for expire_s: forgotten at the next period
	const uint64_t later = 7 * S + (uint64_t)(set.expire_s * 1e9);
	n.tick(later);
	CHECK(n.contacts().others().count(cl));
	n.tick(later + 2 * S);
	CHECK(!n.contacts().others().count(cl));
}

// direct_both_ways: that a node is heard directly says nothing of whether it hears this one. A node asks another through
// others too when what it sent it directly for two poll periods has not been heard, as far as the other said
// (HEARD in what it sent directly; what others pass on from it does not count). What a node sends to a node or
// a client says whether it heard that one directly within two periods; HEARD is taken off a message before
// anything looks at its flags. With direct_both_ways off: heard from directly within two periods alone.
void test_relay_heard()
{
	for (bool on : { true, false }) {
		Layout lay = ring_layout(2, 2, 8, 2, 0);
		Settings set = settings_for_tests();
		set.direct_both_ways = on;
		FakeIo io;
		Node n(lay, default_link, set, 4, io, io);
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.membership().load_epoch(), true);
		auto from = [&](uint64_t t, int x, bool heard_you, int via) {	// a record of node x, through via (-1: directly)
			NodeRecord r;
			r.shard = lay.home(x);
			r.ready = true;
			Msg m = record_msg(r, x, 0);
			if (heard_you)
				m.h.flags |= HEARD;
			if (via >= 0) {
				Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
				w.h.src = via;
				w.h.pos = 4;
				w.h.flags = HEARD;	// node via hears this node
				w.data = pack_inner(m);
				n.message(t, std::move(w));
			} else
				n.message(t, std::move(m));
		};
		bool heard = false, heard_relays = true;	// what the question said: heard node 1, ... the relays
		auto relayed = [&](uint64_t t) {	// asks node 1 at t: sent through others too?
			io.out.clear();
			ProtocolTest::clock(n).event_at(t);
			Msg q = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
			q.data = pack_names({ ValueName{ V_PARTIAL, 0, 1, 3 } });
			ProtocolTest::transport(n).ask_to(1, std::move(q));
			bool through = false, straight = false;
			for (const auto &[to, m] : io.out)
				if (m.h.type == K_RELAY && m.h.pos == 1 && (to == 2 || to == 3)) {
					through = true;
					heard_relays = heard_relays && (m.h.flags & HEARD);
				} else if (m.h.type == K_PULL && to == 1) {
					straight = true;
					heard = (m.h.flags & HEARD) != 0;
				}
			CHECK(straight);
			return through;
		};
		for (int x : { 1, 2, 3 })
			from(2 * S, x, true, -1);
		CHECK(n.contacts().of(1).unheard == 0);
		CHECK(!relayed(2 * S + 2) && heard && n.contacts().of(1).unheard == 2 * S + 2);
		// from 3 s on node 1 is heard directly every second, but it does not hear this node, and says so
		for (uint64_t t = 3; t <= 5; t++) {
			for (int x : { 2, 3 })
				from(t * S, x, true, -1);
			from(t * S, 1, false, -1);
			if (t == 4)
				CHECK(!relayed(4 * S + 2));	// two periods after the first message to it: not past them
		}
		CHECK(n.contacts().of(1).unheard == 2 * S + 2 && n.contacts().of(1).direct == 5 * S);
		CHECK(relayed(5 * S + 2) == on && heard);	// past them: through others too, while heard directly
		// node 1 says it heard this node: directly only
		from(6 * S, 1, true, -1);
		CHECK(n.contacts().of(1).unheard == 0 && !relayed(6 * S + 2) && n.contacts().of(1).unheard == 6 * S + 2);
		// what node 2 passes on from node 1, saying it heard this node, does not count
		for (uint64_t t = 7; t <= 9; t++) {
			from(t * S, 1, false, -1);
			from(t * S + 1, 1, true, 2);
		}
		CHECK(n.contacts().of(1).unheard == 6 * S + 2 && n.contacts().of(1).direct == 9 * S);
		CHECK(relayed(9 * S + 2) == on && heard_relays);
		// to a node heard directly within two periods (2, at 9 s + 1, as the relay): HEARD; not (3, at 5 s)
		io.out.clear();
		ProtocolTest::clock(n).event_at(9 * S + 3);
		ProtocolTest::transport(n).to(2, make_msg((uint16_t)K_PULL, 1, 0, 0, 0), false);
		ProtocolTest::transport(n).to(3, make_msg((uint16_t)K_PULL, 1, 0, 0, 0), false);
		CHECK(io.out.size() == 2 && (io.out[0].second.h.flags & HEARD) && !(io.out[1].second.h.flags & HEARD));
		// a pull that came directly from node 1, which does not say it hears this node: the answer (not here) goes
		// directly and through others too; from node 2, which says so, directly only
		auto pulled = [&](uint64_t t, int x) {	// x pulls directly at t: answers to x, directly and through others
			Msg q = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
			q.h.src = x;
			q.h.flags = x == 2 ? HEARD : 0;
			q.data = pack_names({ ValueName{ V_PARTIAL, 0, 1, 3 } });
			io.out.clear();
			n.message(t, std::move(q));
			std::pair<int, int> k{ 0, 0 };
			for (const auto &[to, m] : io.out) {
				k.first += to == x && m.h.type == K_RECORD;
				k.second += m.h.type == K_RELAY && m.h.pos == x;
			}
			return k;
		};
		CHECK(pulled(9 * S + 4, 1) == std::make_pair(1, on ? 1 : 0));
		CHECK(pulled(9 * S + 5, 2) == std::make_pair(1, 0));
		// a client: its poll heard directly, the answer says so; two periods later, not
		Msg poll = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		poll.h.src = 8;
		poll.h.step = 1;
		io.out.clear();
		n.message(10 * S, std::move(poll));
		CHECK(io.out.size() == 1 && io.out[0].first == 8 && why_of(io.out[0].second) == REC_POLL &&
		      (io.out[0].second.h.flags & HEARD));
		io.out.clear();
		ProtocolTest::clock(n).event_at(12 * S + 1);
		ProtocolTest::transport(n).to(8, make_msg((uint16_t)K_VALUE, 1, 0, 0, 0), false);
		CHECK(io.out.size() == 1 && !(io.out[0].second.h.flags & HEARD));
		// HEARD is taken off before the flags are looked at: records passed on, with it, are taken as such
		Msg of = passed_on_msg({ { 6, 2, true, (uint64_t)5 << 32 } }, 2);
		of.h.flags |= HEARD;
		n.message(13 * S, std::move(of));
		CHECK(n.directory().version_of(6, n.membership().version()) == (uint64_t)5 << 32 && n.directory()[6].shard == 2);
	}
}

// The same, the client's side: it asks a node through others when it has not heard from it directly for two
// periods, and a node that is gone only every four periods.
void test_client_relay()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Client c(lay, set, io, 8, client_start(set, 1, { 5, 5 }, 4));
	c.start(1 * S);
	auto from = [&](uint64_t t, int x, int via) {	// a record of node x, through via (-1: directly); x hears the client
		NodeRecord r;
		r.shard = lay.home(x);
		r.ready = true;
		Msg m = record_msg(r, x);
		m.h.flags |= HEARD;
		if (via >= 0) {
			Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
			w.h.src = via;
			w.h.pos = 8;
			w.data = pack_inner(m);
			c.message(t, std::move(w));
		} else
			c.message(t, std::move(m));
	};
	auto relayed = [&](uint64_t t) {	// asks node 1 at t: through others too?
		io.out.clear();
		ProtocolTest::now(c) = t;
		Msg q = ProtocolTest::msg(c, K_PULL);
		q.data = pack_names({ ValueName{ V_TOKEN, 0, 0, 1 } });
		ProtocolTest::ask_to(c, 1, std::move(q));
		bool through = false, straight = false;
		for (const auto &[to, m] : io.out) {
			through = through || (m.h.type == K_RELAY && m.h.pos == 1);
			straight = straight || (m.h.type == K_PULL && to == 1);
		}
		CHECK(straight);
		return through;
	};
	for (int x = 0; x < lay.N; x++)
		from(1 * S + 1, x, -1);
	for (uint64_t t = 2; t <= 5; t++) {
		for (int x = 0; x < lay.N; x++)
			if (x != 1)
				from(t * S, x, -1);
		from(t * S + 1, 1, 2);
	}
	CHECK(!relayed(2 * S + 2));			// heard directly a period ago
	CHECK(relayed(5 * S + 2));			// directly four periods ago, through 2 since
	std::vector<bool> got;
	for (uint64_t t = 6; t <= 15; t++) {
		for (int x = 0; x < lay.N; x++)
			if (x != 1)
				from(t * S, x, -1);
		got.push_back(relayed(t * S + 2));
	}
	CHECK(c.nodes().gone(1, c.now()));
	// heard (through 2) at 5 s + 1 ns, gone_ms 4 s: gone from 9 s. Through others at 6, 7, 8;
	// gone, four periods after the last time: 12
	CHECK(got == (std::vector<bool>{ true, true, true, false, false, false, true, false, false, false }));
}

// direct_both_ways, of a client: a node asks a client through others too while the client, heard directly, does not
// say it hears this node; the client says whether it hears a node in what it sends it
void test_relay_heard_client()
{
	for (bool on : { true, false }) {
		Layout lay = ring_layout(2, 2, 8, 2, 0);
		Settings set = settings_for_tests();
		set.direct_both_ways = on;
		FakeIo io;
		Node n(lay, default_link, set, 4, io, io);
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.membership().load_epoch(), true);
		const int cl = lay.N;
		auto poll = [&](uint64_t t, bool heard_you) {	// a poll from the client, directly
			Msg m = make_msg((uint16_t)K_POLL, 1, 0, -1, 0);
			m.h.src = cl;
			if (heard_you)
				m.h.flags |= HEARD;
			n.message(t, std::move(m));
		};
		auto relayed = [&](uint64_t t) {	// asks the client for the request at t: through others too?
			io.out.clear();
			ProtocolTest::clock(n).event_at(t);
			Msg q = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
			q.data = pack_names({ ValueName{ V_REQ, 0, 0, 0 } });
			ProtocolTest::transport(n).ask_to(cl, std::move(q));
			bool through = false, straight = false;
			for (const auto &[to, m] : io.out) {
				through = through || (m.h.type == K_RELAY && m.h.pos == cl);
				straight = straight || (m.h.type == K_PULL && to == cl);
			}
			CHECK(straight);
			return through;
		};
		auto nodes = [&](uint64_t t) {	// nodes 2 and 3 heard directly, hearing this node
			for (int x : { 2, 3 }) {
				NodeRecord r;
				r.shard = lay.home(x);
				r.ready = true;
				Msg m = record_msg(r, x, 0);
				m.h.flags |= HEARD;
				n.message(t, std::move(m));
			}
		};
		nodes(2 * S);
		poll(2 * S + 1, true);	// answered directly: unheard from then
		CHECK(n.contacts().of(cl).unheard == 2 * S + 1 && !relayed(2 * S + 2));
		// heard directly every second from 3 s on, but the client does not say it hears this node
		for (uint64_t t = 3; t <= 5; t++) {
			nodes(t * S);
			poll(t * S + 1, false);
		}
		CHECK(n.contacts().of(cl).direct == 5 * S + 1 && n.contacts().of(cl).unheard == 2 * S + 1);
		CHECK(relayed(5 * S + 2) == on);
		nodes(6 * S);
		poll(6 * S + 1, true);	// it says it does (the poll's answer starts a new count): directly only
		CHECK(n.contacts().of(cl).unheard == 6 * S + 1 && !relayed(6 * S + 2));
	}
	// the client's messages say whether it heard the node directly within two periods
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.direct_both_ways = true;
	FakeIo io;
	Client c(lay, set, io, 8, client_start(set, 1, { 5, 5 }, 4));
	c.start(1 * S);
	NodeRecord r;
	r.shard = lay.home(1);
	r.ready = true;
	c.message(2 * S, record_msg(r, 1));
	auto said = [&](uint64_t t) {	// the client's question to node 1 at t says it heard node 1?
		io.out.clear();
		ProtocolTest::now(c) = t;
		Msg q = ProtocolTest::msg(c, K_PULL);
		q.data = pack_names({ ValueName{ V_TOKEN, 0, 0, 1 } });
		ProtocolTest::ask_to(c, 1, std::move(q));
		for (const auto &[to, m] : io.out)
			if (to == 1 && m.h.type == K_PULL)
				return (m.h.flags & HEARD) != 0;
		CHECK(false);
		return false;
	};
	CHECK(said(3 * S));
	CHECK(!said(5 * S));
}

// direct_both_ways, the client's side: it asks a node through others too when what it sent it directly for two periods has
// not been heard, as far as the node said; HEARD is taken off before a record's flags are looked at.
void test_client_relay_heard()
{
	for (bool on : { true, false }) {
		Layout lay = ring_layout(2, 2, 8, 2, 0);
		Settings set = settings_for_tests();
		set.direct_both_ways = on;
		FakeIo io;
		Client c(lay, set, io, 8, client_start(set, 1, { 5, 5 }, 4));
		c.start(1 * S);
		auto from = [&](uint64_t t, int x, bool heard_you) {	// a record of node x, directly
			NodeRecord r;
			r.shard = lay.home(x);
			r.ready = true;
			Msg m = record_msg(r, x);
			if (heard_you)
				m.h.flags |= HEARD;
			c.message(t, std::move(m));
		};
		auto relayed = [&](uint64_t t) {	// asks node 1 at t: through others too?
			io.out.clear();
			ProtocolTest::now(c) = t;
			Msg q = ProtocolTest::msg(c, K_PULL);
			q.data = pack_names({ ValueName{ V_TOKEN, 0, 0, 1 } });
			ProtocolTest::ask_to(c, 1, std::move(q));
			bool through = false, straight = false;
			for (const auto &[to, m] : io.out) {
				through = through || (m.h.type == K_RELAY && m.h.pos == 1);
				straight = straight || (m.h.type == K_PULL && to == 1);
			}
			CHECK(straight);
			return through;
		};
		for (int x = 0; x < lay.N; x++)
			from(1 * S + 1, x, true);
		CHECK(c.nodes().contact(1).unheard == 0 && !relayed(1 * S + 2) && c.nodes().contact(1).unheard == 1 * S + 2);
		for (uint64_t t = 2; t <= 4; t++) {
			for (int x = 0; x < lay.N; x++)
				from(t * S, x, x != 1);
			if (t == 3)
				CHECK(!relayed(3 * S + 2));	// two periods after the first message to it: not past them
		}
		CHECK(c.nodes().contact(1).unheard == 1 * S + 2 && c.nodes().contact(1).direct == 4 * S && relayed(4 * S + 2) == on);
		// the client's answer to a question that came directly: through others too on the same terms
		auto pulled = [&](uint64_t t) {	// node 1 pulls the request directly: answered through others too?
			Msg q = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
			q.h.src = 1;
			q.data = pack_names({ ValueName{ V_REQ, 0, 0, 0 } });
			io.out.clear();
			c.message(t, std::move(q));
			bool straight = false, through = false;
			for (const auto &[to, m] : io.out) {
				straight = straight || (to == 1 && m.h.type == K_REQUEST);
				through = through || (m.h.type == K_RELAY && m.h.pos == 1);
			}
			CHECK(straight);
			return through;
		};
		CHECK(pulled(4 * S + 3) == on);
		from(5 * S, 1, true);
		CHECK(c.nodes().contact(1).unheard == 0 && !relayed(5 * S + 2) && !pulled(5 * S + 3));
		// a poll's answer with HEARD is taken as one
		NodeRecord r;
		r.shard = 3;
		r.ready = true;
		Msg a = record_msg(r, 2, REC_POLL, 1);
		a.h.step = 7;
		a.h.flags |= HEARD;
		c.message(6 * S, std::move(a));
		CHECK(c.nodes().of(2).t == 6 * S && c.nodes().shard_of(2) == 3);
	}
}

// The relay feature in the middle: a message for another node is passed on as this node's (its
// receiver answers through this node; a runtime would otherwise take this node's address for the
// asker's); one for this node is handled as if it came from the node inside, and the answer goes
// back the way it came; a relay inside a relay is not. A checkpoint or a whole state passed on goes behind what else
// this node sends (On its way)
void test_relay_middle()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
	Msg pull = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
	pull.h.attempt = make_attempt(1, -1);
	pull.h.src = 0;
	pull.data = pack_names({ ValueName{ V_REQ, 0, 0, 0 } });
	auto relay = [&](int pos, const Msg &inner) {
		Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
		w.h.src = 1;
		w.h.pos = pos;
		w.data = pack_inner(inner);
		io.out.clear();
		n.message(3 * S, std::move(w));
	};
	relay(6, pull);			// for node 6: passed on to it
	CHECK(io.out.size() == 1 && io.out[0].first == 6 && io.out[0].second.h.type == K_RELAY && io.out[0].second.h.pos == 6 &&
	      io.out[0].second.h.src == 4 && io.out[0].second.data == pack_inner(pull));
	relay(4, pull);			// for this node: node 0 pulls the request, through node 1
	Msg inner;
	CHECK(io.out.size() == 1 && io.out[0].first == 1 && io.out[0].second.h.type == K_RELAY && io.out[0].second.h.pos == 0);
	CHECK(unpack_inner(io.out[0].second.data, inner) && inner.h.type == K_REQUEST && inner.h.src == 4 &&
	      inner.h.bytes == inner.data.size());
	CHECK(n.contacts().of(0).heard == 3 * S && n.contacts().of(0).direct == 0 && n.contacts().of(1).direct == 3 * S);
	Msg twice = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
	twice.h.src = 0;
	twice.h.pos = 4;
	twice.data = pack_inner(pull);
	relay(4, twice);
	CHECK(io.out.empty());
	// a checkpoint or a whole state passed on whole goes behind what else this node sends (On its way), over its
	// connection: with its link up busy, not at once; the small pull at once still
	ProtocolTest::transport(n).up.set_free_at(3 * S + 100 * MS);
	for (uint16_t k : { (uint16_t)K_CHECKPOINT, (uint16_t)K_STATE }) {
		Msg big = make_msg(k, 1, 0, 0, 0);
		big.h.src = 0;
		big.data.assign(3 * default_link.datagram_max, 1);
		relay(6, big);
		CHECK(io.out.empty() && n.transport().up.queued().size() == 1 && n.transport().up.queued().back().reliable && n.transport().up.queued().back().dst == 6);
		const int reliably = io.reliably;
		n.woken(3 * S + 100 * MS);
		CHECK(io.out.size() == 1 && io.out[0].first == 6 && io.reliably == reliably + 1 && io.out[0].second.data == pack_inner(big) &&
		      n.transport().up.queued().empty());
		ProtocolTest::transport(n).up.set_free_at(3 * S + 100 * MS);
	}
	relay(6, pull);
	CHECK(io.out.size() == 1 && io.out[0].first == 6);
	set.relay = false;		// the feature off
	relay(6, pull);
	CHECK(io.out.empty());
}
