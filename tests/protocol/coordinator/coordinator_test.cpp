// Tests of a request's coordinator (protocol/coordinator/coordinator.h): its word that it has every token, its questions through third nodes.
#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace protocol;

// poll_done, the coordinator's side: its polls say it has every token once it has them, not before, nor while held (the
// simulation's, until it has checked the run)
TEST(coordinator_done)
{
	Layout layout = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	auto flags = [&](Coordinator &c, uint64_t t) {	// its poll of the period at t
		io.out.clear();
		c.tick(t);
		std::set<uint16_t> f;
		for (const auto &[to, m] : io.out)
			if (m.h.type == MsgKind::poll)
				f.insert(m.h.flags);
		return f;
	};
	Coordinator a(layout, set, io, 8, coordinator_start(set, 1, { 5, 5 }, 4, { 70, 71 }));
	a.start(1 * S);
	CHECK(!a.done() && flags(a, 2 * S) == (std::set<uint16_t>{ 0 }));
	Coordinator b(layout, set, io, 8, coordinator_start(set, 1, { 5, 5 }, 4, { 70, 71, 72, 73 }));
	b.start(1 * S);
	CHECK(b.done() && flags(b, 2 * S) == (std::set<uint16_t>{ poll_done }));
	Coordinator::Simulation sim{ -1, true };	// the simulation's: done held
	b.simulation = &sim;
	CHECK(flags(b, 3 * S) == (std::set<uint16_t>{ 0 }));
	sim.hold_done = false;
	CHECK(flags(b, 4 * S) == (std::set<uint16_t>{ poll_done }));
	// with its last token it says so at once (not held), and has told it once every node not failed answered since
	for (bool held : { false, true }) {
		Coordinator c(layout, set, io, 8, coordinator_start(set, 1, { 5, 5 }, 4, { 70, 71 }));
		c.start(1 * S);
		Coordinator::Simulation sim{ -1, held };
		c.simulation = &sim;
		auto token = [&](uint64_t t, int k) {
			Msg m = make_msg(MsgKind::value, 1, 0, 0, 0);
			name_value(m.h, ValueName{ v_token, 0, 0, c.M - 1 + k });
			m.h.src = 0;
			m.data.resize(4);
			const int32_t tok = 70 + k;
			memcpy(m.data.data(), &tok, 4);
			io.out.clear();
			c.message(t, std::move(m));
		};
		uint32_t first = 0;	// the poll that said it has every token: its first, at once (it had not polled)
		auto polls_done = [&] {
			int k = 0;
			for (const auto &[to, m] : io.out)
				if (m.h.type == MsgKind::poll && (m.h.flags & poll_done)) {
					k++;
					first = poll_in(m).number;
				}
			return k;
		};
		token(1 * S + 1, 2);
		CHECK(!c.done() && polls_done() == 0);
		token(1 * S + 2, 3);
		CHECK(c.done() && polls_done() == (held ? 0 : layout.N) && first == (held ? 0 : 1) && !c.told_done());
		if (held)
			continue;
		auto answer = [&](uint64_t t, int x, uint32_t poll) {
			NodeRecord r;
			r.shard = layout.home(x);
			r.ready = true;
			r.version = 1u << 20;
			Msg m = record_msg(r, x, rec_poll, 1);
			m.h.step = poll;
			c.message(t, std::move(m));
		};
		for (int x = 0; x < layout.N; x++)
			answer(1 * S + 3, x, x == 5 ? first - 1 : first);	// node 5 answers an earlier poll
		CHECK(!c.told_done());
		answer(1 * S + 4, 5, first);
		CHECK(c.told_done());
	}
}

// The same, the coordinator's side: it asks a node through others when it has not heard from it directly for two
// periods, and a node that has failed only every four periods.
TEST(coordinator_relay)
{
	Layout layout = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Coordinator c(layout, set, io, 8, coordinator_start(set, 1, { 5, 5 }, 4));
	c.start(1 * S);
	auto from = [&](uint64_t t, int x, int via) {	// a record of node x, through via (-1: directly); x hears the coordinator
		NodeRecord r;
		r.shard = layout.home(x);
		r.ready = true;
		Msg m = record_msg(r, x);
		m.h.flags |= heard_flag;
		if (via >= 0) {
			Msg w = make_msg(MsgKind::relay, 0, 0, 0, 0);
			w.h.src = via;
			w.h.pos = 8;
			w.data = pack_inner(m);
			c.message(t, std::move(w));
		} else
			c.message(t, std::move(m));
	};
	auto relayed = [&](uint64_t t) {	// asks node 1 at t, a period's: through others too?
		io.out.clear();
		c.tick(t);	// a period: it polls, and pulls the tokens it lacks of stage 0's nodes
		bool through = false, straight = false;
		for (const auto &[to, m] : io.out) {
			through = through || (m.h.type == MsgKind::relay && m.h.pos == 1);
			straight = straight || (m.h.type == MsgKind::pull && to == 1);
		}
		CHECK(straight);
		return through;
	};
	for (int x = 0; x < layout.N; x++)
		from(1 * S + 1, x, -1);
	for (uint64_t t = 2; t <= 5; t++) {
		for (int x = 0; x < layout.N; x++)
			if (x != 1)
				from(t * S, x, -1);
		from(t * S + 1, 1, 2);
	}
	CHECK(!relayed(2 * S + 2));			// heard directly a period ago
	CHECK(relayed(5 * S + 2));			// directly four periods ago, through 2 since
	std::vector<bool> got;
	for (uint64_t t = 6; t <= 15; t++) {
		for (int x = 0; x < layout.N; x++)
			if (x != 1)
				from(t * S, x, -1);
		got.push_back(relayed(t * S + 2));
	}
	CHECK(c.nodes().failed(1, 15 * S + 2));	// as of the last period
	// heard (through 2) at 5 s + 1 ns, failure_timeout_ms 4 s: failed from 9 s. Through others at 6, 7, 8;
	// failed, four periods after the last time: 12
	CHECK(got == (std::vector<bool>{ true, true, true, false, false, false, true, false, false, false }));
}

// A node heard back, the coordinator's side: it asks a node through others too when what it sent it directly for two periods has
// not been heard, as far as the node said; heard_flag is taken off before a record's flags are looked at.
TEST(coordinator_relay_heard)
{
	{
		Layout layout = ring_layout(2, 2, 8, 2, 0);
		Settings set = settings_for_tests();
		FakeIo io;
		Coordinator c(layout, set, io, 8, coordinator_start(set, 1, { 5, 5 }, 4));
		c.start(1 * S);
		auto from = [&](uint64_t t, int x, bool heard_you) {	// a record of node x, directly
			NodeRecord r;
			r.shard = layout.home(x);
			r.ready = true;
			Msg m = record_msg(r, x);
			if (heard_you)
				m.h.flags |= heard_flag;
			c.message(t, std::move(m));
		};
		auto relayed = [&](uint64_t t) {	// asks node 1 at t, a period's: through others too?
			io.out.clear();
			c.tick(t);	// a period: it polls, and pulls the tokens it lacks of stage 0's nodes
			bool through = false, straight = false;
			for (const auto &[to, m] : io.out) {
				through = through || (m.h.type == MsgKind::relay && m.h.pos == 1);
				straight = straight || (m.h.type == MsgKind::pull && to == 1);
			}
			CHECK(straight);
			return through;
		};
		for (int x = 0; x < layout.N; x++)
			from(1 * S + 1, x, true);
		CHECK(c.nodes().contact(1).unheard == 0 && !relayed(1 * S + 2) && c.nodes().contact(1).unheard == 1 * S + 2);
		for (uint64_t t = 2; t <= 4; t++) {
			for (int x = 0; x < layout.N; x++)
				from(t * S, x, x != 1);
			if (t == 3)
				CHECK(!relayed(3 * S + 2));	// two periods after the first message to it: not past them
		}
		CHECK(c.nodes().contact(1).unheard == 1 * S + 2 && c.nodes().contact(1).direct == 4 * S && relayed(4 * S + 2));
		// the coordinator's answer to a question that came directly: through others too on the same terms
		auto pulled = [&](uint64_t t) {	// node 1 pulls the request directly: answered through others too?
			Msg q = make_msg(MsgKind::pull, 1, 0, 0, 0);
			q.h.src = 1;
			q.data = ask_data({ ValueName{ v_request, 0, 0, 0 } });
			io.out.clear();
			c.message(t, std::move(q));
			bool straight = false, through = false;
			for (const auto &[to, m] : io.out) {
				straight = straight || (to == 1 && m.h.type == MsgKind::request);
				through = through || (m.h.type == MsgKind::relay && m.h.pos == 1);
			}
			CHECK(straight);
			return through;
		};
		CHECK(pulled(4 * S + 3));
		from(5 * S, 1, true);
		CHECK(c.nodes().contact(1).unheard == 0 && !relayed(5 * S + 2) && !pulled(5 * S + 3));
		// a poll's answer with heard_flag is taken as one
		NodeRecord r;
		r.shard = 3;
		r.ready = true;
		Msg a = record_msg(r, 2, rec_poll, 1);
		a.h.step = 7;
		a.h.flags |= heard_flag;
		c.message(6 * S, std::move(a));
		CHECK(c.nodes().of(2).t == 6 * S && c.nodes().shard_of(2) == 3);
	}
}
