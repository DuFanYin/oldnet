// Tests of a request's client (protocol/coordinator/client.h): its word that it has every token, its questions through third nodes.
#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace base;
using namespace protocol;

// POLL_DONE, the client's side: its polls say it has every token once it has them, not before, nor while held (the
// simulation's, until it has checked the run)
void test_client_done()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	auto flags = [&](Client &c) {
		io.out.clear();
		ProtocolTest::now(c) = 2 * S;
		ProtocolTest::poll(c);
		std::set<uint16_t> f;
		for (const auto &[to, m] : io.out)
			if (m.h.type == K_POLL)
				f.insert(m.h.flags);
		return f;
	};
	Client a(lay, set, io, 8, client_start(set, 1, { 5, 5 }, 4, { 70, 71 }));
	a.start(1 * S);
	CHECK(!a.done() && flags(a) == (std::set<uint16_t>{ 0 }));
	Client b(lay, set, io, 8, client_start(set, 1, { 5, 5 }, 4, { 70, 71, 72, 73 }));
	b.start(1 * S);
	CHECK(b.done() && flags(b) == (std::set<uint16_t>{ POLL_DONE }));
	b.simulation.hold_done = true;
	CHECK(flags(b) == (std::set<uint16_t>{ 0 }));
	b.simulation.hold_done = false;
	CHECK(flags(b) == (std::set<uint16_t>{ POLL_DONE }));
	// with its last token it says so at once (not held), and has told it once every node not gone answered since
	for (bool held : { false, true }) {
		Client c(lay, set, io, 8, client_start(set, 1, { 5, 5 }, 4, { 70, 71 }));
		c.start(1 * S);
		c.simulation.hold_done = held;
		auto token = [&](uint64_t t, int k) {
			Msg m = make_msg((uint16_t)K_VALUE, 1, 0, 0, 0);
			name_value(m.h, ValueName{ V_TOKEN, 0, 0, c.M - 1 + k });
			m.h.src = 0;
			m.data.resize(4);
			const int32_t tok = 70 + k;
			memcpy(m.data.data(), &tok, 4);
			io.out.clear();
			c.message(t, std::move(m));
		};
		auto polls_done = [&] {
			int k = 0;
			for (const auto &[to, m] : io.out)
				k += m.h.type == K_POLL && (m.h.flags & POLL_DONE);
			return k;
		};
		token(1 * S + 1, 2);
		CHECK(!c.done() && polls_done() == 0 && c.done_poll() == 0);
		token(1 * S + 2, 3);
		CHECK(c.done() && polls_done() == (held ? 0 : lay.N) && c.done_poll() == (held ? 0 : c.polls().poll_no()) && !c.told_done());
		if (held)
			continue;
		auto answer = [&](uint64_t t, int x, uint32_t poll) {
			NodeRecord r;
			r.shard = lay.home(x);
			r.ready = true;
			r.version = 1u << 20;
			Msg m = record_msg(r, x, REC_POLL, 1);
			m.h.step = poll;
			c.message(t, std::move(m));
		};
		for (int x = 0; x < lay.N; x++)
			answer(1 * S + 3, x, x == 5 ? c.done_poll() - 1 : c.done_poll());	// node 5 answers an earlier poll
		CHECK(!c.told_done());
		answer(1 * S + 4, 5, c.done_poll());
		CHECK(c.told_done());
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
		q.data = ask_data({ ValueName{ V_TOKEN, 0, 0, 1 } });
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
			q.data = ask_data({ ValueName{ V_TOKEN, 0, 0, 1 } });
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
			q.data = ask_data({ ValueName{ V_REQ, 0, 0, 0 } });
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
