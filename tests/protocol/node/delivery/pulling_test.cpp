// Tests of asking for the values a request waits for (protocol/node/delivery/pulling.h).
#include <cstring>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace protocol;

// Partial sums of one all-reduce pulled whole go to one node in one pull when a node known to have one of them has
// another (it gives their sum once for all of them, when it has it): 2 stages of 3 shards; node 6 (shard 0) waits
// for shard 1's and shard 2's partial sums; node 8 says it has both, node 7 shard 2's alone. The node asked for them
// (one_asked_for_it) is neither: they are pulled once its answer is overdue, and missing_timeout_ms after node 8 said so
TEST(pull_grouped)
{
	const uint64_t q = 20 * ns_per_ms;
	TestBed b(6, 3);
	for (int x : { 2, 7, 8 })
		b.told(x, x % 6, true);
	const NodeRequest &c = b.c();
	CHECK(c.computing().on() && c.computing().step() == 0);
	const ValueName a1{ v_partial, 0, 1, 0 }, a2{ v_partial, 0, 2, 0 };
	const uint64_t t0 = b.t + 1;
	b.n->partial_out(t0, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1 });
	b.n->tick(t0 + q);	// asked about
	const int one = b.d().receiving.asked_of(b.n->assignment().roles().group(a1));
	CHECK(one >= 0 && one != 7 && one != 8, std::format("asked for them: node {}", one));
	b.t = t0 + q + 1 * ns_per_ms;
	b.said(8, { a1, a2 }, name_have, 1);
	b.said(7, { a2 }, name_have, 1);
	b.io.out.clear();
	const uint64_t due = std::max(b.t + q, t0 + q + q + 2 * ms_ns(b.set.trip_ms));	// none of its answers timed: a round trip
	b.n->tick(due - 1);
	CHECK(pulls_of(b.io).empty());
	b.n->tick(due);
	const auto p = pulls_of(b.io);
	CHECK(p.size() == 1 && p[0].first == 8 && p[0].second.size() == 2);
	for (const PullItem &w : p.empty() ? std::vector<PullItem>{} : p[0].second)
		CHECK(w.how == PullMode::all && (w.name == a1 || w.name == a2));
}

// Questions by progress. A node of stage 0 that knows of a request by a value of it, before any coordinator of it is
// heard: the request pulled at once of the node that sent the value, and no question more with nobody to ask; a
// coordinator heard of after it is asked at once. Nothing of a value
// came while pieces of its all-reduce still come: not asked about until nothing has come for missing_timeout_ms.
TEST(questions_by_progress)
{
	{
		Layout layout = ring_layout(2, 2, 8, 2);
		Settings set = settings_for_tests();
		FakeIo io;
		Node n(layout, default_link, set, 4, io, io, io, io);
		n.start(1 * S, 1, layout.stores[4]);
		n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
		n.message(2 * S, value_from(ValueName{ v_partial, 0, 1, 0 }, { 4, 1, 1 }, 5));
		const NodeRequest &c = n.requests().at(1).request;
		const ValueName req{ v_request, 0, 0, 0 };
		uint64_t t = 2 * S;
		for (; t < 2 * S + ms_ns(set.ask_after_ms) + S + 100 * ns_per_ms; t += n.tick_ns())
			n.tick(t);
		const auto told = pulls_of(io);
		CHECK(c.wait().values() == std::vector<ValueName>{ req } && told.size() == 1 && told[0].first == 5 &&
		      told[0].second.size() == 1 && told[0].second[0].name == req && n.counts().asked == 0);
		io.out.clear();
		Msg q = make_msg(MsgKind::pull, 1, 0, 0, 0);	// coordinator 8 pulls a token: heard of
		q.h.src = 8;
		q.data = ask_data({ ValueName{ v_token, 0, 0, 0 } });
		n.message(t, std::move(q));
		n.tick(t + 1);
		CHECK(pulls_of(io).size() == 1 && pulls_of(io)[0].first == 8 && pulls_of(io)[0].second[0].name == req);
	}
	{
		TestBed b(6, 3);	// stage 0: shards 0 (node 6), 1, 2; one group (node 0 unable to progress): nodes 6, 1, 2
		b.told(2, 2, true);
		b.told(0, 0, false);
		const NodeRequest &c = b.c();
		const ValueName a1{ v_partial, 0, 1, 0 }, a2{ v_partial, 0, 2, 0 };
		b.io.out.clear();
		const uint64_t t0 = b.t + 1, q = ms_ns(b.set.missing_timeout_ms);
		b.n->partial_out(t0, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1 });
		const std::vector<Msg> vs = datagrams(value_from(a1, { 4, 1, 1, 1, 1, 1, 1, 1, 1 }, 1), 2);
		CHECK(vs.size() == 5);
		uint64_t asked_at = 0;
		for (uint64_t t = t0 + ns_per_ms; t < t0 + 200 * ns_per_ms && !asked_at; t += ns_per_ms) {
			if ((t - t0) % (10 * ns_per_ms) == 5 * ns_per_ms && (t - t0) / (10 * ns_per_ms) < vs.size())
				b.n->message(t, Msg(vs[(t - t0) / (10 * ns_per_ms)]));
			b.io.out.clear();
			b.n->tick(t);
			for (const auto &[x, w] : pulls_of(b.io))
				if (w[0].name == a2 && w[0].how == PullMode::ask)
					asked_at = t;
		}
		// a1's last piece came at 45 ms: a2 is asked about missing_timeout_ms after it, not missing_timeout_ms after the wait began
		CHECK(c.values().has(a1) && asked_at == t0 + 45 * ns_per_ms + q);
	}
}

// A value a node has is pulled from it, whatever the value's pushing node says (Pull): a partial sum nothing of which came,
// that node 5 has, is pulled whole from node 5 once missing_timeout_ms has passed since it said so (it does not push it
// here: the nodes of a shard make a value within that of each other, so the push of node 1 could still come), though node 1 (it pushes shard 1's partial sums here: node 0 on
// shard 2, one group, nodes 4 and 1) says it has not made it yet, and node 1 is not asked about it again (its pieces are pulled, from node 5 and then from node 1
// if node 5 gives none). Its "not yet" shows that the value is not missing, not that it comes soon: waiting for it, a
// pushing node slower than the other node of its shard would set the stage's pace.
TEST(slow_pusher)
{
	const ValueName a1{ v_partial, 0, 1, 0 };
	for (bool pusher_first : { true, false }) {
		TestBed b;
		b.told(0, 2, true);
		const NodeRequest &c = b.c();
		const uint64_t q = ms_ns(b.set.missing_timeout_ms);
		const uint64_t t0 = b.t + 1;
		b.n->partial_out(t0, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1 });
		b.io.out.clear();
		b.n->tick(t0 + q);
		std::set<int> asked;
		for (const auto &[x, w] : pulls_of(b.io))
			if (w[0].name == a1)
				asked.insert(x);
		CHECK(asked.count(1) && asked.count(5));
		auto whole_from_5 = [&] {
			for (const auto &[x, w] : pulls_of(b.io))
				if (x == 5 && w[0].how == PullMode::all && w[0].name == a1)
					return true;
			return false;
		};
		auto asked_1 = [&] {	// a question to node 1 (not a pull of the value's pieces)
			for (const auto &[x, w] : pulls_of(b.io))
				if (x == 1 && w[0].name == a1 && (w[0].how == PullMode::ask || w[0].how == PullMode::say))
					return true;
			return false;
		};
		b.t = t0 + q + 10 * ns_per_ms;
		b.io.out.clear();
		if (pusher_first)
			b.said(1, { a1 }, 0, 1);	// not yet
		b.said(5, { a1 }, name_have, 1);
		if (!pusher_first)
			b.said(1, { a1 }, 0, 1);
		CHECK(c.heard.answers.reply(a1, 5) == PullReply::has && c.heard.answers.reply(a1, 1) == PullReply::not_yet);
		b.n->tick(b.t + 1);	// node 5 does not push it here: within missing_timeout_ms of its word, nothing pulled
		CHECK(!whole_from_5() && !asked_1());
		const uint64_t after = b.t + ms_ns(b.set.missing_timeout_ms);
		b.n->tick(after + 1);	// then pulled from it
		CHECK(whole_from_5() && !asked_1());
		bool again = false;
		for (uint64_t t = after + 2; t < after + 2 * q + 40 * ns_per_ms; t += ns_per_ms) {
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
TEST(one_asked_for_it)
{
	const uint64_t q = 20 * ns_per_ms;
	for (bool answers : { true, false }) {
		TestBed b;
		b.told(1, 1, true);
		const RequestDelivery &d = b.d();
		const NodeRequest &c = d.request;
		const ValueName a1{ v_partial, 0, 1, 0 };
		const uint64_t t0 = b.t + 1;
		b.n->partial_out(t0, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1 });
		b.io.out.clear();
		b.n->tick(t0 + q);
		std::set<int> asked;
		for (const auto &[x, w] : pulls_of(b.io))
			asked.insert(x);
		const int one = d.receiving.asked_of(b.n->assignment().roles().group(a1));
		CHECK(asked.size() >= 2 && asked.count(one));
		const int other = *std::find_if(asked.begin(), asked.end(), [&](int x) { return x != one; });
		b.t = t0 + q + 1 * ns_per_ms;
		b.said(other, { a1 }, name_have, 1);
		const uint64_t word = b.t;	// when the other said it has it
		// the one asked for it overdue: missing_timeout_ms and as long as its answer takes (none timed: a round trip)
		const uint64_t overdue = t0 + q + q + 2 * ms_ns(b.set.trip_ms);
		b.io.out.clear();
		b.n->tick(overdue - 1);	// the one asked for it neither answered nor overdue: nothing pulled
		CHECK(pulls_of(b.io).empty());
		if (answers) {
			b.t = overdue - 1;
			b.said(one, { a1 }, 0, 1);	// it has not
		}
		// answered, or overdue, and missing_timeout_ms after the other said it has it (it does not push it here): pulled
		// whole from the other
		b.n->tick(std::max(overdue, word + ms_ns(b.set.missing_timeout_ms)));
		const auto p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == other && p[0].second.size() == 1 && p[0].second[0].how == PullMode::all && p[0].second[0].name == a1);
	}
	{	// the one asked for it did not answer the question before (asked again, overdue): no evidence that its answer
		// comes, and what another node says it has is pulled from that one, not waiting for that answer: as soon as
		// missing_timeout_ms has passed since it said so (it does not push it here: its pusher's push awaited until then)
		TestBed b;
		b.told(1, 1, true);
		const RequestDelivery &d = b.d();
		const NodeRequest &c = d.request;
		const ValueName a1{ v_partial, 0, 1, 0 };
		const uint64_t t0 = b.t + 1;
		b.n->partial_out(t0, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1 });
		b.n->tick(t0 + q);
		b.io.out.clear();
		const uint64_t again = t0 + q + q + 2 * ms_ns(b.set.trip_ms);	// overdue: none of their answers timed, a round trip
		b.n->tick(again);		// no answers: asked again
		std::set<int> asked;
		for (const auto &[x, w] : pulls_of(b.io))
			asked.insert(x);
		const int one = d.receiving.asked_of(b.n->assignment().roles().group(a1));
		CHECK(asked.size() >= 2 && asked.count(one) && d.asked.unanswered(one) == 1);
		const int other = *std::find_if(asked.begin(), asked.end(), [&](int x) { return x != one; });
		b.t = again + 1 * ns_per_ms;
		b.said(other, { a1 }, name_have, 1);
		const uint64_t word = b.t;
		b.io.out.clear();
		b.n->tick(word + ms_ns(b.set.missing_timeout_ms));
		const auto p = pulls_of(b.io);
		CHECK(!d.asked.overdue(one, b.n->clock(), b.n->set) && p.size() == 1 && p[0].first == other && p[0].second[0].how == PullMode::all && p[0].second[0].name == a1);
	}
	{	// node 6 (stage 1) pulls step 0's input whole from node 2; pieces come from node 2 and from node 0: the rest
		// from node 2, though node 0 comes first in ask_order
		TestBed b(6);
		const RequestDelivery &d = b.d();
		b.told(2, 2, true);
		b.told(4, 0, true);	// node 4 pushes shard 0's output, not node 0: node 0 comes before node 2 in ask_order
		const ValueName h0{ v_hidden, 0, 0, 0 };
		b.io.out.clear();
		b.said(2, { h0 }, name_have, 1);	// node 2 does not push it here (node 4 does): pulled once missing_timeout_ms has
							// passed since it said so, no other answer awaited
		const uint64_t t1 = b.t + ms_ns(b.set.missing_timeout_ms);
		b.n->tick(t1);
		auto p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 2 && p[0].second[0].how == PullMode::all);
		const std::vector<Msg> vs = datagrams(value_from(h0, { 1, 2, 3, 4, 5, 6 }, 2), 2);
		Msg late = vs[2];
		late.h.src = 0;
		b.io.out.clear();
		b.n->message(t1 + 1 * ns_per_ms, Msg(vs[0]));		// node 2's answer took 1 ms
		b.n->message(t1 + 2 * ns_per_ms, std::move(late));	// piece 1 missing (node 2 may send it still)
		CHECK(d.receiving.incoming_of(h0)->came_from(0) && d.receiving.incoming_of(h0)->came_from(2));
		b.n->tick(t1 + 2 * ns_per_ms + q - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t1 + 2 * ns_per_ms + q);	// the missing timeout passed: piece 1 from node 2 again (and stage 0's
							// handoff partial sums, of which nothing came, asked about)
		p.clear();
		for (const auto &[x, ws] : pulls_of(b.io))
			for (const PullItem &w : ws)
				if (w.name == h0)
					p.push_back({ x, { w } });
		CHECK(p.size() == 1 && p[0].first == 2 && p[0].second[0].how == PullMode::these && p[0].second[0].wants(1));
	}
}

// Pull: how long a node's answer takes (AskedPeers::answer_time): before one came, a round trip at the latest (twice
// trip_ms), so that its answer is not overdue before the network could have brought it; then as long as its last took
TEST(answer_time)
{
	const Settings set = settings_for_tests();
	NodeClock clock;
	AskedPeers a;
	const uint64_t t = 10 * S, q = ms_ns(set.missing_timeout_ms), trip = 2 * ms_ns(set.trip_ms);
	CHECK(a.answer_time(1, set) == trip);
	a.asked_now(1, t);
	clock.event_at(t + q + trip - 1);
	CHECK(!a.overdue(1, clock, set));
	clock.event_at(t + q + trip);
	CHECK(a.overdue(1, clock, set));
	a.answered(1, t + 30 * ns_per_ms);	// it answered 30 ms after the pull
	CHECK(a.answer_time(1, set) == 30 * ns_per_ms);
}

// Pull: a node is silent once two of its answers in a row are missing: asked again and that answer overdue too, and so
// still once asked a third time (it is asked again as soon as it is overdue: the nodes asked first must not have to
// fall due in one tick to be silent together); an answer ends it
TEST(silent)
{
	const Settings set = settings_for_tests();
	NodeClock clock;
	AskedPeers a;
	const uint64_t t = 10 * S, w = ms_ns(set.missing_timeout_ms) + a.answer_time(1, set);	// none timed: a round trip
	clock.event_at(t);
	CHECK(!a.silent(1, clock, set));
	a.asked_now(1, t - w);	// asked once, overdue: one answer missing
	CHECK(a.overdue(1, clock, set) && !a.silent(1, clock, set));
	a.asked_now(1, t);	// asked again
	CHECK(!a.silent(1, clock, set));
	clock.event_at(t + 2 * w);	// that one overdue too
	CHECK(a.silent(1, clock, set));
	a.asked_now(1, clock.now());	// asked a third time: still silent
	CHECK(!a.overdue(1, clock, set) && a.silent(1, clock, set));
	a.answered(1, clock.now());	// it answered
	CHECK(!a.silent(1, clock, set));
}

