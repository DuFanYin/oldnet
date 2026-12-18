// Tests of a node's questions through third nodes (protocol/node/delivery/transport.h).
#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace base;
using namespace protocol;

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
		q.data = ask_data({ ValueName{ V_PARTIAL, 0, 1, 3 } });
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
		q.data = ask_data({ ValueName{ V_REQ, 0, 0, 0 } });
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
			q.data = ask_data({ ValueName{ V_PARTIAL, 0, 1, 3 } });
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
			q.data = ask_data({ ValueName{ V_PARTIAL, 0, 1, 3 } });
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
			q.data = ask_data({ ValueName{ V_REQ, 0, 0, 0 } });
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
		q.data = ask_data({ ValueName{ V_TOKEN, 0, 0, 1 } });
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
	pull.data = ask_data({ ValueName{ V_REQ, 0, 0, 0 } });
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
