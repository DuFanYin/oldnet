// Tests of asking for the values a request waits for (protocol/node/delivery/pulling.h).
#include <cstring>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace base;
using namespace protocol;

// Partial sums of one all-reduce pulled whole go to one node in one pull when a node known to have one of them has
// another (it gives their sum once for all of them, when it has it): 2 stages of 3 shards; node 6 (shard 0) waits
// for shard 1's and shard 2's partial sums; node 8 says it has both, node 7 shard 2's alone
void test_pull_grouped()
{
	const uint64_t q = 20 * MS;
	TestBed b(6, {}, 3);
	for (int x : { 2, 7, 8 })
		b.told(x, x % 6, true);
	const NodeRequest &c = b.c();
	CHECK(c.computing.on() && c.computing.step() == 0);
	const ValueName a1{ V_PARTIAL, 0, 1, 0 }, a2{ V_PARTIAL, 0, 2, 0 };
	const uint64_t t0 = b.t + 1;
	b.n->partial_out(t0, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
	b.n->tick(t0 + q);	// asked about
	b.t = t0 + q + 1 * MS;
	b.said(8, { a1, a2 }, NAME_HAVE, 1);
	b.said(7, { a2 }, NAME_HAVE, 1);
	b.io.out.clear();
	b.n->tick(b.t + q);
	const auto p = pulls_of(b.io);
	CHECK(p.size() == 1 && p[0].first == 8 && p[0].second.size() == 2);
	for (const PullItem &w : p.empty() ? std::vector<PullItem>{} : p[0].second)
		CHECK(w.how == WANT_ALL && (w.name == a1 || w.name == a2));
}

// Questions by progress. A question with nobody to ask is none: a client heard of after it is asked at once (a
// node of stage 0 that knows of a request by a value of it, before any client of it is heard). Nothing of a value
// came while pieces of its all-reduce still come: not asked about until nothing has come for quiet_ms.
void test_questions_by_progress()
{
	{
		Layout lay = ring_layout(2, 2, 8, 2, 0);
		Settings set = settings_for_tests();
		FakeIo io;
		Node n(lay, default_link, set, 4, io, io);
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.membership().load_epoch(), true);
		n.message(2 * S, value_from(ValueName{ V_PARTIAL, 0, 1, 0 }, { 4, 1, 1 }, 5));
		NodeRequest &c = ProtocolTest::requests(n).at(1);
		const ValueName req{ V_REQ, 0, 0, 0 };
		uint64_t t = 2 * S;
		for (; t < 2 * S + ms_ns(set.ask_after_ms) + S + 100 * MS; t += n.tick_ns())
			n.tick(t);
		CHECK(c.wait.values() == std::vector<ValueName>{ req } && ProtocolTest::asked(c.asked).empty() && n.counts().asked == 0);
		io.out.clear();
		Msg q = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);	// client 8 pulls a token: heard of
		q.h.src = 8;
		q.data = ask_data({ ValueName{ V_TOKEN, 0, 0, 0 } });
		n.message(t, std::move(q));
		n.tick(t + 1);
		CHECK(pulls_of(io).size() == 1 && pulls_of(io)[0].first == 8 && pulls_of(io)[0].second[0].name == req);
	}
	{
		TestBed b(6, {}, 3);	// stage 0: shards 0 (node 6), 1, 2
		b.told(2, 2, true);
		const NodeRequest &c = b.c();
		const ValueName a1{ V_PARTIAL, 0, 1, 0 }, a2{ V_PARTIAL, 0, 2, 0 };
		b.io.out.clear();
		const uint64_t t0 = b.t + 1, q = ms_ns(b.set.quiet_ms);
		b.n->partial_out(t0, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		const std::vector<Msg> vs = pieces_of(value_from(a1, { 4, 1, 1, 1, 1, 1, 1, 1, 1 }, 1), 2);
		CHECK(vs.size() == 5);
		uint64_t asked_at = 0;
		for (uint64_t t = t0 + MS; t < t0 + 200 * MS && !asked_at; t += MS) {
			if ((t - t0) % (10 * MS) == 5 * MS && (t - t0) / (10 * MS) < vs.size())
				b.n->message(t, Msg(vs[(t - t0) / (10 * MS)]));
			b.io.out.clear();
			b.n->tick(t);
			for (const auto &[x, w] : pulls_of(b.io))
				if (w[0].name == a2 && w[0].how == WANT_ASK)
					asked_at = t;
		}
		// a1's last piece came at 45 ms: a2 is asked about quiet_ms after it, not quiet_ms after the wait began
		CHECK(c.values.has(a1) && asked_at == t0 + 45 * MS + q);
	}
}

// A value a node has is pulled from it, whatever the value's pusher says (Pull): a partial sum nothing of which came,
// that node 5 has, is pulled whole from node 5 at once though node 1 (it pushes shard 1's partial sums) says it has
// not made it yet, and node 1 is not asked about it again (its pieces are pulled, from node 5 and then from node 1
// if node 5 gives none). Its "not yet" shows that the value is not lost, not that it comes soon: waiting for it, a
// pusher slower than the other node of its shard would set the stage's pace.
void test_slow_pusher()
{
	const ValueName a1{ V_PARTIAL, 0, 1, 0 };
	for (bool pusher_first : { true, false }) {
		TestBed b;
		const NodeRequest &c = b.c();
		const uint64_t q = ms_ns(b.set.quiet_ms);
		const uint64_t t0 = b.t + 1;
		b.n->partial_out(t0, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		b.io.out.clear();
		b.n->tick(t0 + q);
		std::set<int> asked;
		for (const auto &[x, w] : pulls_of(b.io))
			if (w[0].name == a1)
				asked.insert(x);
		CHECK(asked.count(1) && asked.count(5));
		auto whole_from_5 = [&] {
			for (const auto &[x, w] : pulls_of(b.io))
				if (x == 5 && w[0].how == WANT_ALL && w[0].name == a1)
					return true;
			return false;
		};
		auto asked_1 = [&] {	// a question to node 1 (not a pull of the value's pieces)
			for (const auto &[x, w] : pulls_of(b.io))
				if (x == 1 && w[0].name == a1 && (w[0].how == WANT_ASK || w[0].how == WANT_SAY))
					return true;
			return false;
		};
		b.t = t0 + q + 10 * MS;
		if (pusher_first)
			b.said(1, { a1 }, 0, 1);	// not yet
		b.said(5, { a1 }, NAME_HAVE, 1);
		if (!pusher_first)
			b.said(1, { a1 }, 0, 1);
		CHECK(c.values.reply(a1, 5) == HAS && c.values.reply(a1, 1) == NOT_YET);
		b.io.out.clear();
		b.n->tick(b.t + 1);
		CHECK(whole_from_5() && !asked_1());
		bool again = false;
		for (uint64_t t = b.t + 2; t < b.t + 2 * q + 40 * MS; t += MS) {
			b.io.out.clear();
			b.n->tick(t);
			again = again || asked_1();
		}
		CHECK(!again);
	}
}

// A value is asked for from one node (the first of ask_order), the others only to say; while that one has not answered
// and is not overdue, nothing of it is pulled from another that says it has it. A value pulled whole from a node, of
// which pieces came from it and from another node, is pulled the rest of from the same node.
void test_one_asked_for_it()
{
	const uint64_t q = 20 * MS;
	for (bool answers : { true, false }) {
		TestBed b;
		b.told(1, 1, true);
		const NodeRequest &c = b.c();
		const ValueName a1{ V_PARTIAL, 0, 1, 0 };
		const uint64_t t0 = b.t + 1;
		b.n->partial_out(t0, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		b.io.out.clear();
		b.n->tick(t0 + q);
		std::set<int> asked;
		for (const auto &[x, w] : pulls_of(b.io))
			asked.insert(x);
		const int one = c.values.asked_of(b.n->membership().roles().group(a1));
		CHECK(asked.size() >= 2 && asked.count(one));
		const int other = *std::find_if(asked.begin(), asked.end(), [&](int x) { return x != one; });
		b.t = t0 + q + 1 * MS;
		b.said(other, { a1 }, NAME_HAVE, 1);
		b.io.out.clear();
		b.n->tick(t0 + 2 * q - 1);	// the one asked for it neither answered nor overdue: nothing pulled
		CHECK(pulls_of(b.io).empty());
		if (answers) {
			b.t = t0 + 2 * q - 1;
			b.said(one, { a1 }, 0, 1);	// it has not
		}
		b.n->tick(t0 + 2 * q);		// answered, or overdue: pulled whole from the other
		const auto p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == other && p[0].second.size() == 1 && p[0].second[0].how == WANT_ALL && p[0].second[0].name == a1);
	}
	{	// the one asked for it did not answer the question before (asked again, overdue): no evidence that its answer
		// comes, and what another node says it has is pulled from that one at once
		TestBed b;
		b.told(1, 1, true);
		const NodeRequest &c = b.c();
		const ValueName a1{ V_PARTIAL, 0, 1, 0 };
		const uint64_t t0 = b.t + 1;
		b.n->partial_out(t0, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		b.n->tick(t0 + q);
		b.io.out.clear();
		b.n->tick(t0 + 2 * q);		// no answers: asked again
		std::set<int> asked;
		for (const auto &[x, w] : pulls_of(b.io))
			asked.insert(x);
		const int one = c.values.asked_of(b.n->membership().roles().group(a1));
		CHECK(asked.size() >= 2 && asked.count(one) && c.asked.unanswered(one) == 1);
		const int other = *std::find_if(asked.begin(), asked.end(), [&](int x) { return x != one; });
		b.t = t0 + 2 * q + 1 * MS;
		b.said(other, { a1 }, NAME_HAVE, 1);
		b.io.out.clear();
		b.n->tick(t0 + 2 * q + 2 * MS);
		const auto p = pulls_of(b.io);
		CHECK(!c.asked.overdue(one, b.n->clock(), b.n->set) && p.size() == 1 && p[0].first == other && p[0].second[0].how == WANT_ALL && p[0].second[0].name == a1);
	}
	{	// node 6 (stage 1) pulls step 0's input whole from node 2; pieces come from node 2 and from node 0: the rest
		// from node 2, though node 0 comes first in ask_order
		TestBed b(6);
		const NodeRequest &c = b.c();
		b.told(2, 2, true);
		b.told(4, 0, true);	// node 4 pushes shard 0's output, not node 0: node 0 comes before node 2 in ask_order
		const ValueName h0{ V_HIDDEN, 0, 0, 0 };
		b.io.out.clear();
		b.said(2, { h0 }, NAME_HAVE, 1);	// pulled at once: no other answer is awaited
		const uint64_t t1 = b.t + 1;
		b.n->tick(t1);
		auto p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 2 && p[0].second[0].how == WANT_ALL);
		const std::vector<Msg> vs = pieces_of(value_from(h0, { 1, 2, 3, 4, 5, 6 }, 2), 2);
		Msg late = vs[2];
		late.h.src = 0;
		b.io.out.clear();
		b.n->message(t1 + 1 * MS, Msg(vs[0]));		// node 2's answer took 1 ms
		b.n->message(t1 + 2 * MS, std::move(late));	// piece 1 missing (node 2 may send it still)
		CHECK(c.values.coming_of(h0)->came_from(0) && c.values.coming_of(h0)->came_from(2));
		b.n->tick(t1 + 2 * MS + q - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t1 + 2 * MS + q);	// the link quiet: piece 1 from node 2 again
		p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 2 && p[0].second[0].how == WANT_THESE && p[0].second[0].wants(1));
	}
}

// Pull: a node is silent once two of its answers in a row are missing: asked again and that answer overdue too, and so
// still once asked a third time (it is asked again as soon as it is overdue: the nodes asked first must not have to
// fall due in one tick to be silent together); an answer ends it
void test_silent()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);
	NodeRequest c;
	const uint64_t t = 10 * S, q = ms_ns(set.quiet_ms);
	ProtocolTest::clock(n).event_at(t);
	CHECK(!c.asked.silent(1, n.clock(), n.set));
	ProtocolTest::pulled_at(c.asked)[1] = t - q;	// asked once, overdue: one answer missing
	ProtocolTest::asked(c.asked)[1].unanswered = 0;
	CHECK(c.asked.overdue(1, n.clock(), n.set) && !c.asked.silent(1, n.clock(), n.set));
	ProtocolTest::pulled_at(c.asked)[1] = t;	// asked again
	ProtocolTest::asked(c.asked)[1].unanswered = 1;
	CHECK(!c.asked.silent(1, n.clock(), n.set));
	ProtocolTest::clock(n).event_at(t + 2 * q);	// that one overdue too
	CHECK(c.asked.silent(1, n.clock(), n.set));
	ProtocolTest::pulled_at(c.asked)[1] = n.clock().now();	// asked a third time: still silent
	ProtocolTest::asked(c.asked)[1].unanswered = 2;
	CHECK(!c.asked.overdue(1, n.clock(), n.set) && c.asked.silent(1, n.clock(), n.set));
	ProtocolTest::pulled_at(c.asked).erase(1);	// it answered
	ProtocolTest::asked(c.asked)[1].unanswered = 0;
	CHECK(!c.asked.silent(1, n.clock(), n.set));
}
