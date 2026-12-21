// Tests of when a value waited for is pulled (protocol/node/delivery/pull_timing.h): by what shows it made, missing, still coming.
#include <cstring>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace protocol;

// Pull by what came: a missing piece that a later one came after is lost, and pulled at once, it alone; the missing
// pieces after every one that came are pulled once nothing has come for missing_timeout_ms (until then they may be on
// their way), by a bitmap, from one node (the one its pieces came from first), and from the next when that one
// gave none in missing_timeout_ms and as long as its answer takes (none timed: a round trip); a value of which nothing came is asked about, and its pieces pulled from one node that said it has
// it, not before one that said it is in flight could have sent it; none of it came after missing_timeout_ms and as long as
// that node's answer took, from that node once more, and from the next once none came for as long as a value not
// begun to come is waited for (ask_after_ms) and as its answer took. A value coming ahead of being waited for is
// pulled the same way: a piece of it known missing, at once, or, of a value that comes with its parity, once the parity
// came (with_parity).
TEST(pulls_by_piece)
{
	const ValueName a1{ v_partial, 0, 1, 0 };
	const uint64_t q = 20 * ns_per_ms;
	{
		TestBed b;
		const NodeRequest &c = b.c();
		b.n->partial_out(++b.t, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1 });
		const std::vector<Msg> vs = datagrams(value_from(a1, { 4, 1, 1 }, 5), 2);
		const uint64_t t1 = b.t + 1;
		b.n->message(t1, Msg(vs[0]));
		CHECK(pulls_of(b.io).empty());
		b.fresh();
		b.n->tick(t1 + q - 1);		// pieces came lately: the rest may be in flight
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t1 + q);
		auto p = pulls_of(b.io);	// the missing piece, from node 5 (it sent pieces of it), it alone
		CHECK(p.size() == 1 && p[0].first == 5 && p[0].second.size() == 1 && p[0].second[0].how == PullMode::these);
		CHECK(p[0].second[0].name == a1 && p[0].second[0].wants(1) && !p[0].second[0].wants(0));
		CHECK(b.n->counts().pulled_pieces == 1 && b.n->counts().asked == 0);
		b.fresh();
		const uint64_t trip = 2 * ms_ns(b.n->set.trip_ms);	// how long node 5's answer takes: none timed, a round trip
		b.n->tick(t1 + q + q + trip - 1);	// pulled lately
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t1 + q + q + trip);		// none came from node 5: from node 1
		p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 1 && p[0].second[0].how == PullMode::these && p[0].second[0].wants(1));
		b.n->message(t1 + q + q + trip + 1, Msg(vs[1]));
		CHECK(b.io.adds.size() == 1 && b.io.adds[0].partials[1] == (std::vector<char>{ 4, 1, 1 }));
	}
	{	// a piece came after one missing: that one is lost, pulled at once (from node 1, which does not push it here: no
		// parity comes); the one after may be in flight
		TestBed b;
		const NodeRequest &c = b.c();
		b.n->partial_out(++b.t, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1, 1, 1 });
		const std::vector<Msg> vs = datagrams(value_from(a1, { 4, 1, 1, 1, 1 }, 1), 2);
		CHECK(vs.size() == 3);
		b.fresh();
		const uint64_t t1 = b.t + 1;
		b.n->message(t1, Msg(vs[1]));
		auto p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 1 && p[0].second.size() == 1 && p[0].second[0].how == PullMode::these);
		CHECK(p[0].second[0].wants(0) && !p[0].second[0].wants(1) && !p[0].second[0].wants(2));
		CHECK(b.n->counts().pulled_pieces == 1 && b.n->counts().asked == 0);
		b.fresh();
		b.n->message(t1 + 1, Msg(vs[2]));	// none missing but piece 0, pulled lately
		b.n->tick(t1 + q - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->message(t1 + q, Msg(vs[0]));
		CHECK(b.io.adds.size() == 1 && b.io.adds[0].partials[1] == (std::vector<char>{ 4, 1, 1, 1, 1 }));
	}
	{	// nothing came: asked about once the missing timeout passes; one says it has it, one that it is in flight. Node 0
		// on shard 2: one group, nodes 4 and 1, node 5 a hot standby
		TestBed b;
		b.told(1, 1, true);
		b.told(0, 2, true);
		const RequestDelivery &d = b.d();
		const NodeRequest &c = d.request;
		b.fresh();
		const uint64_t t0 = b.t + 1;
		b.n->partial_out(t0, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1 });
		b.n->tick(t0 + q - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t0 + q);
		auto p = pulls_of(b.io);	// a question, to the nodes asked first that can have it: shard 1's (and 0's, its own)
		CHECK(p.size() >= 2 && b.n->counts().asked == p.size() && b.n->counts().asked_say == p.size() - 1);
		for (const auto &[x, w] : p)	// one asked for it (the first of ask_order), the others only to say
			CHECK(w.size() == 1 && w[0].how == (x == d.receiving.asked_of(b.n->assignment().roles().group(a1)) ? PullMode::ask : PullMode::say) && w[0].name == a1);
		b.t = t0 + q + 30 * ns_per_ms - 1;	// the answers 30 ms after the questions
		b.said(5, { a1 }, name_have, 1);
		b.said(1, { a1 }, name_in_flight, 51);	// node 1 (it pushes shard 1's partial sums): in flight, for 50 ms more at most
		CHECK(c.heard.answers.reply(a1, 1) == PullReply::in_flight && c.heard.answers.reply(a1, 5) == PullReply::has);
		b.fresh();
		const uint64_t t2 = b.t;
		b.t = t2 + 40 * ns_per_ms;
		b.said(5, { a1 }, name_have, 1);	// a record of node 5's not pulled for: no answer's time
		CHECK(d.asked.answer_time(5, b.n->set) == 30 * ns_per_ms);
		b.n->tick(t2 + 50 * ns_per_ms + q - 10);	// node 1's may still come
		CHECK(pulls_of(b.io).empty());
		const uint64_t t3 = t2 + 50 * ns_per_ms + q + 1;
		b.n->tick(t3);	// all of it, from node 5: it has it, and does not push shard 1's
		b.settle();
		p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 5 && p[0].second.size() == 1 && p[0].second[0].how == PullMode::all && p[0].second[0].name == a1);
		// none of it came after missing_timeout_ms and as long as node 5's answer took, from when it pulled (as soon as that
		// was due, woken for it): the pull may have been lost, from node 5 once more
		const uint64_t pulled = b.io.sent_at((size_t)(std::find_if(b.io.sent().begin(), b.io.sent().end(), [](const auto &x) {
						     return x.second.h.type == MsgKind::pull;
					     }) - b.io.sent().begin()));
		b.fresh();
		const uint64_t t4 = pulled + q + 30 * ns_per_ms;
		b.n->tick(t4 - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t4);
		p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 5 && p[0].second.size() == 1 && p[0].second[0].how == PullMode::all && p[0].second[0].name == a1);
		// none after that either, in as long again: node 5 has failed, or busier than its last answer showed: from
		// node 1, not after a fixed time
		b.fresh();
		b.n->tick(t4 + q + 30 * ns_per_ms - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t4 + q + 30 * ns_per_ms);
		p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 1 && p[0].second.size() == 1 && p[0].second[0].how == PullMode::all && p[0].second[0].name == a1);
		// node 1's pieces: how long its answer took, kept for the next wait
		Msg v = value_from(a1, { 4, 1, 1 }, 1);
		b.n->message(t4 + q + 30 * ns_per_ms + 12 * ns_per_ms, std::move(v));
		CHECK(d.asked.answer_time(1, b.n->set) == 12 * ns_per_ms && !d.asked.pulled(1));
	}
	for (int lost : { 1, 2 }) {	// node 6 (stage 1) waits for H(0, 0); H(0, 1) comes ahead, from node 4 alone (node 0
					// unable to progress), with its parity: H(0, 0), which node 4 sent before, is lost,
					// pulled whole at once. Of H(0, 1), its first piece lost, the parity puts it together;
					// its first two, they are pulled when the parity came
		TestBed b(6);
		b.told(4, 0, true);
		b.told(0, 0, false);
		const RequestDelivery &d = b.d();
		const NodeRequest &c = d.request;
		const ValueName h0{ v_hidden, 0, 0, 0 }, h1{ v_hidden, 0, 0, 1 };
		CHECK(std::count(c.wait().values().begin(), c.wait().values().end(), h0) == 1 && !std::count(c.wait().values().begin(), c.wait().values().end(), h1));
		const Msg v1 = value_from(h1, { 1, 2, 3, 4, 5, 6 }, 4);
		const std::vector<Msg> vs = datagrams(v1, 2);
		b.fresh();
		for (int i = lost; i < 3; i++)
			b.n->message(++b.t, Msg(vs[i]));
		const auto p0 = pulls_of(b.io);
		CHECK(p0.size() == 1 && p0[0].first == 4 && p0[0].second.size() == 1 && p0[0].second[0].name == h0 &&
		      p0[0].second[0].how == PullMode::all && d.receiving.incoming(h1));
		b.fresh();
		b.n->message(++b.t, parity_piece(v1, 2));
		std::vector<std::pair<int, PullItem>> p;	// of H(0, 1) (H(0, 0) is asked about of node 0 too)
		for (const auto &[x, ws] : pulls_of(b.io))
			for (const PullItem &w : ws)
				if (w.name == h1)
					p.emplace_back(x, w);
		if (lost == 1)
			CHECK(p.empty() && !d.receiving.incoming(h1));
		else
			CHECK(p.size() == 1 && p[0].first == 4 && p[0].second.wants(0) && p[0].second.wants(1) && !p[0].second.wants(2));
	}
}

// Of a value that comes with its parity (node 2 pushes shard 2's partial sums to node 6, one group: node 0 unable to
// progress, nodes 7 and 8 not known), a piece
// missing by what came after it is not pulled before the parity came, which puts one piece together (how 0: none
// pulled); two lost, they are pulled when it came (how 1); the parity lost too, missing_timeout_ms after the value's last piece
// came, the node woken then (reached): the missing timeout passed (how 2), or not, another value's pieces coming (how 3)
TEST(parity_awaited)
{
	const ValueName a2{ v_partial, 0, 2, 0 };
	for (int how : { 0, 1, 2, 3 }) {
		TestBed b(6, 3);
		b.told(2, 2, true);
		b.told(0, 0, false);
		TestNode &n = *b.n;
		const RequestDelivery &d = b.d();
		const NodeRequest &c = d.request;
		uint64_t t = b.t + 1;
		n.partial_out(t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1 });
		const Msg v2 = value_from(a2, { 4, 1, 1, 1, 1, 1, 1, 1, 1 }, 2);
		const std::vector<Msg> twos = datagrams(v2, 2);
		CHECK(twos.size() == 5);
		auto pulled = [&](PullItem &got) {
			for (const auto &[x, ws] : pulls_of(b.io))
				for (const PullItem &w : ws)
					if (w.name == a2 && x == 2) {
						got = w;
						return true;
					}
			return false;
		};
		b.fresh();
		PullItem w;
		n.message(t += ns_per_ms, Msg(twos[0]));
		n.message(t += ns_per_ms, Msg(twos[2]));	// piece 1 lost
		n.message(t += ns_per_ms, Msg(twos[3]));
		if (how != 1)
			n.message(t += ns_per_ms, Msg(twos[4]));
		CHECK(!pulled(w) && d.receiving.incoming(a2) && d.receiving.incoming_of(a2)->n_missing() == (how == 1 ? 1 : 1));
		if (how >= 2) {
			const uint64_t due = t + ms_ns(b.set.missing_timeout_ms);
			const std::vector<Msg> other = datagrams(value_from(ValueName{ v_partial, 1, 1, 0 }, std::vector<char>(40, 1), 1), 2);
			for (size_t i = 0; how == 3 && i < 6; i++)	// the missing timeout not passed
				n.message(t + (i + 1) * 3 * ns_per_ms, Msg(other[i]));
			b.io.wakes.clear();
			n.tick(due - 1);
			CHECK(!pulled(w) && std::find(b.io.wakes.begin(), b.io.wakes.end(), due) != b.io.wakes.end());
			b.io.at(due);
			CHECK(pulled(w) && w.how == PullMode::these && w.wants(1) && !w.wants(0) && !w.wants(4));
			continue;
		}
		n.message(t += ns_per_ms, parity_piece(v2, 2));
		if (how == 0)
			CHECK(!pulled(w) && !d.receiving.incoming(a2));
		else
			CHECK(pulled(w) && w.how == PullMode::these && w.wants(1) && w.wants(4) && !w.wants(0) && !w.wants(2) && !w.wants(3));
	}
}

// A missing value is found by what comes after it from the node that sends it (the making order): node 6 (shard 0) waits at
// all-reduce 0 for shard 1's and shard 2's partial sums; shard 2's come piece by piece (the missing timeout has not passed), shard 1's
// does not (how 0: nothing of it; how 1: its first piece of two). One group, node 0 unable to progress: nodes 6, 1 and 2.
// A partial sum of all-reduce 1 from node 7 (shard 1, a hot standby) shows shard 1's of all-reduce 0 made, nothing
// more: none is pulled. The same from node 1, which pushes shard 1's to node 6,
// shows that node 1 sent it before: it is missing, and pulled from node 1 at once, whole or its missing piece. Passed on by
// another node (how 2), it shows nothing: another path, in no order with node 1's own.
TEST(lost_by_order)
{
	for (int how : { 0, 1, 2 }) {
		TestBed b(6, 3);
		b.told(2, 2, true);
		b.told(7, 1, true);
		b.told(0, 0, false);
		TestNode &n = *b.n;
		const NodeRequest &c = b.c();
		const ValueName a1{ v_partial, 0, 1, 0 }, a2{ v_partial, 0, 2, 0 }, later{ v_partial, 1, 1, 0 };
		uint64_t t = b.t + 1;
		n.partial_out(t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1 });
		const std::vector<Msg> twos = datagrams(value_from(a2, { 4, 1, 1, 1, 1, 1, 1, 1, 1 }, 2), 2);
		const std::vector<Msg> ones = datagrams(value_from(a1, { 4, 1, 1, 1 }, 1), 2);
		CHECK(twos.size() == 5 && ones.size() == 2);
		if (how == 1)
			n.message(t += ns_per_ms, Msg(ones[0]));
		auto pulled = [&](PullItem &got) {	// a1 pulled from node 1
			for (const auto &[x, ws] : pulls_of(b.io))
				for (const PullItem &w : ws)
					if (w.name == a1 && x == 1) {
						got = w;
						return true;
					}
			return false;
		};
		auto asked = [&] {
			for (const auto &[x, ws] : pulls_of(b.io))
				for (const PullItem &w : ws)
					if (w.name == a1)
						return true;
			return false;
		};
		n.message(t += ns_per_ms, Msg(twos[0]));
		b.fresh();
		n.message(t += ns_per_ms, value_from(later, { 5, 1 }, 7));
		n.tick(t += ns_per_ms);
		CHECK(!asked() && c.wait().values() == (std::vector<ValueName>{ a1, a2 }));	// shown made, not missing
		n.message(t += ns_per_ms, Msg(twos[1]));
		if (how == 2) {
			Msg w = make_msg(MsgKind::relay, 0, 0, 0, 0);
			w.h.src = 9;
			w.h.pos = 6;
			w.data = pack_inner(value_from(later, { 5, 1 }, 1));
			n.message(t += ns_per_ms, std::move(w));
		} else
			n.message(t += ns_per_ms, value_from(later, { 5, 1 }, 1));
		CHECK(t - b.t < (uint64_t)ms_ns(b.set.missing_timeout_ms));	// the missing timeout has not passed
		if (how == 2) {
			CHECK(!asked() && n.counts().missing_by_order == 0);
			continue;
		}
		PullItem w;
		CHECK(pulled(w) && n.counts().missing_by_order == 1);
		if (how == 0)
			CHECK(w.how == PullMode::all);
		else
			CHECK(w.how == PullMode::these && w.count == 2 && !w.wants(0) && w.wants(1));
	}
}

// A value of which nothing came is missing once its pushing node says straight that it has it, none of it in flight (its push to
// this node, if any, left before its answer, and one node's datagrams to another keep their order): node 4 (shard 0)
// waits at all-reduce 0 for shard 1's partial sum, which node 1 pushes (node 0 unable to progress: one group, nodes 4
// and 1; node 5 a hot standby). Node 5's record says it has done step 0: as its wait begins, node 4 asks nodes 0, 1
// and 5, node 5 for it (it has it by that evidence). Node 5's of all-reduce 1 keeps the missing timeout from passing.
// Node 1 says it has it (how 0), then node 5: pulled whole at once, though node 0 has not answered and the missing
// timeout has not passed. Passed on by another node (how 1), node 1's answer shows nothing (another path): pulled once the
// missing timeout passes, as before. Node 5's alone (how 2: it does not push it) is taken missing_timeout_ms after it
// came, the push of node 1 awaited meanwhile (nothing asked): pulled then.
TEST(lost_by_answer)
{
	for (int how : { 0, 1, 2 }) {
		TestBed b;
		TestNode &n = *b.n;
		const RequestDelivery &d = b.d();
		const NodeRequest &c = d.request;
		const ValueName a1{ v_partial, 0, 1, 0 }, later{ v_partial, 1, 1, 0 };
		b.told(0, 0, false);
		b.told(5, 1, true, 0);
		CHECK(groups_of(n, d).sources(a1, 4) == std::vector<int>{ 1 });
		uint64_t t = b.t + 1;
		n.partial_out(t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1 });
		std::set<int> asked;
		for (const auto &[x, ws] : pulls_of(b.io))
			for (const PullItem &w : ws)
				if (w.name == a1)
					asked.insert(x);
		CHECK(c.wait().values() == std::vector<ValueName>{ a1 } && asked == (std::set<int>{ 0, 1, 5 }));
		CHECK(d.receiving.asked_of(n.assignment().roles().group(a1)) == 5);
		b.fresh();
		n.message(t += ns_per_ms, value_from(later, { 5, 1 }, 5));
		const uint64_t deadline = t + ms_ns(b.set.missing_timeout_ms);	// after the last value that came (Pull)
		CHECK(pulls_of(b.io).empty());
		b.fresh();
		b.t = t + ns_per_ms;
		if (how == 0)
			b.said(1, { a1 }, name_have, 1);
		else if (how == 1) {
			Msg w = make_msg(MsgKind::relay, 0, 0, 0, 0);
			w.h.src = 2;
			w.h.pos = 4;
			w.data = pack_inner(b.said_msg(1, { a1 }, name_have, 1));
			n.message(++b.t, std::move(w));
		}
		CHECK(pulls_of(b.io).empty());	// node 5's answer awaited
		b.said(5, { a1 }, name_have, 1);
		const uint64_t taken = how == 2 ? b.t + ms_ns(b.set.missing_timeout_ms) : deadline;	// node 5's word taken
		CHECK(c.heard.answers.reply(a1, 5) == PullReply::has && d.asked.pulled(0) && b.t < deadline);
		auto pulled = [&] {
			const auto p = pulls_of(b.io);
			return p.size() == 1 && p[0].second.size() == 1 && p[0].second[0].name == a1 && p[0].second[0].how == PullMode::all;
		};
		if (how == 0) {
			CHECK(pulled());
			continue;
		}
		CHECK(pulls_of(b.io).empty());
		n.tick(std::max(deadline, taken) - 1);
		CHECK(pulls_of(b.io).empty());
		n.tick(std::max(deadline, taken));
		CHECK(pulled());
	}
}

// What shows a value missing may be in hand as a wait begins: the value is pulled then, not at the next tick. Node 6
// (shard 0) waits at all-reduce 0 for shard 1's and shard 2's partial sums (one group, node 0 unable to progress: nodes
// 6, 1 and 2). Node 1 sends its partial sum of all-reduce 1 before node 6 has made its own: node 1 passed shard 1's of all-reduce 0, which did not come. As
// node 6 begins to wait, that is pulled whole from node 1 at once; shard 2's, which nothing shows missing, is not pulled
// by piece; the missing timeout has not passed.
TEST(lost_before_the_wait)
{
	TestBed b(6, 3);
	b.told(2, 2, true);
	b.told(7, 1, true);
	b.told(0, 0, false);
	TestNode &n = *b.n;
	const NodeRequest &c = b.c();
	const ValueName a1{ v_partial, 0, 1, 0 }, later{ v_partial, 1, 1, 0 };
	n.message(++b.t, value_from(later, { 5, 1 }, 1));
	const uint64_t deadline = b.t + ms_ns(b.set.missing_timeout_ms);	// after the last value that came (Pull)
	CHECK(c.computing().on() && c.wait().values().empty());
	b.fresh();
	n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1 });
	CHECK(c.wait().values() == (std::vector<ValueName>{ a1, ValueName{ v_partial, 0, 2, 0 } }));
	std::vector<std::tuple<int, ValueName, PullMode>> by_piece;	// the pulls by piece sent (not the asks)
	for (const auto &[x, ws] : pulls_of(b.io))
		for (const PullItem &w : ws)
			if (w.how == PullMode::all || w.how == PullMode::these)
				by_piece.push_back({ x, w.name, w.how });
	CHECK(by_piece == (std::vector<std::tuple<int, ValueName, PullMode>>{ { 1, a1, PullMode::all } }) && b.t < deadline);
}

// A value made long ago is pulled as soon as it is waited for; one at the front after the
// wait, and again at once (once) when a node of the stage tells of the next step, having had it. Node 8 on
// shard 2 (stage 1 of three, with shard 3); node 0 on shard 0 makes its input, node 3 on shard 3 the other
// partial sum of each all-reduce.
TEST(made_pulled_at_once)
{
	Layout layout = ring_layout(3, 2, 12, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode n(layout, default_link, set, 8, io);
	n.start(1 * S, 1, layout.stores[8]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	uint64_t t = 2 * S;
	uint32_t counter = 0;
	auto told = [&](int x, int shard, int32_t done) {
		NodeRecord r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, make_attempt(1, -1), done, true } };
		Msg m = record_msg(r, x);
		n.message(++t, std::move(m));
	};
	auto value = [&](int from, ValueName nm, std::vector<char> d, int32_t pos) {
		Msg m = make_msg(MsgKind::value, 1, 0, nm.step, 1);
		name_value(m.h, nm);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = from;
		m.h.pos = pos;
		m.h.T = 1;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	auto hidden_in = [&](int32_t step) {	// stage 0's output of a step: M, last, the token, the bytes; and its handoff
		WireWriter w;
		w.put<int32_t>(1);
		w.put<int32_t>(7);
		w.put<int32_t>(5);
		w.put<int32_t>(0);
		value(0, ValueName{ v_hidden, 0, 0, step }, w.d, step);
		for (int q : { 0, 1 })
			value(q, ValueName{ v_partial, handoff_allreduce, q, step }, { 1, 1, 1, 1 }, step);
	};
	// pulled that name now, and from whom
	auto pulled = [&](ValueName nm) {
		std::set<int> to;
		for (const auto &[x, m] : io.sent()) {
			std::vector<ValueName> names;
			if (m.h.type == MsgKind::pull && pulled_names(m, names) && std::count(names.begin(), names.end(), nm))
				to.insert(x);
		}
		return to;
	};
	auto done = [&](int32_t step) { step_done(n, ++t, 1, n.requests().at(1).request.kv_cache().version(), step); };
	told(0, 0, -1);
	told(3, 3, -1);
	hidden_in(0);
	const NodeRequest &c = n.requests().at(1).request;
	CHECK(c.computing().on() && c.computing().step() == 0);
	// at the front: the other shard's partial sum is in flight; not pulled before the wait
	io.forget_sent();
	n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3 });
	n.tick(t += 10 * ns_per_ms);
	CHECK(pulled(ValueName{ v_partial, 0, 3, 0 }).empty());
	// node 3 says it has done step 2: the partial sum was made; pulled at the next tick, not after the wait
	CHECK(n.counts().pulls == 0 && n.counts().pulls_at_once == 0);
	told(3, 3, 2);
	n.tick(t += 10 * ns_per_ms);
	CHECK(pulled(ValueName{ v_partial, 0, 3, 0 }) == std::set<int>{ 3 });
	CHECK(n.counts().pulls == 1 && n.counts().pulls_at_once == 1 && n.counts().pulled_partials == 1 && n.counts().pulled_inputs == 0);
	value(3, ValueName{ v_partial, 0, 3, 0 }, { 4 }, 0);
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 1 && c.computing().has_sum(0) && !c.computing().has_sum(1));
	// the next all-reduce: pulled at once, as the partial sum goes out
	io.forget_sent();
	n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 1, { 3 });
	CHECK(pulled(ValueName{ v_partial, 1, 3, 0 }) == std::set<int>{ 3 });
	CHECK(n.counts().pulls_at_once == 2 && n.counts().pulled_partials == 2);
	value(3, ValueName{ v_partial, 1, 3, 0 }, { 4 }, 0);
	// the step done: the next one's input, made long ago, pulled at once from the node that makes it
	io.forget_sent();
	done(0);
	CHECK(!c.computing().on() && pulled(ValueName{ v_hidden, 0, 0, 1 }) == std::set<int>{ 0 });
	CHECK(n.counts().pulls_at_once == 3 && n.counts().pulled_inputs == 1 && n.counts().pulled_partials == 2);
	hidden_in(1);
	done(1);
	hidden_in(2);
	io.forget_sent();
	done(2);
	// step 3 is beyond what anyone said: its input is waited for
	CHECK(c.kv_cache().done() == 2 && pulled(ValueName{ v_hidden, 0, 0, 3 }).empty());
	n.tick(t += 10 * ns_per_ms);
	CHECK(pulled(ValueName{ v_hidden, 0, 0, 3 }).empty());
	const NodeCounts was = n.counts();
	n.tick(t += ms_ns(set.ask_after_ms));	// the wait over (woken for it, a little before), not yet the time to ask again
	CHECK(pulled(ValueName{ v_hidden, 0, 0, 3 }) == std::set<int>{ 0 });
	CHECK(n.counts().pulls == was.pulls + 1 && n.counts().pulled_inputs == was.pulled_inputs + 1 &&
	      n.counts().pulls_at_once == was.pulls_at_once);	// after the wait, not at once
	CHECK(!io.logged("WRONG"));

	// A token too: node 4 on shard 0 (stage 0 of two), node 2 on shard 2 makes the tokens.
	Layout layout2 = ring_layout(2, 2, 8, 2);
	Settings set2 = settings_for_tests();
	FakeIo io2;
	TestNode n2(layout2, default_link, set2, 4, io2);
	n2.start(1 * S, 1, layout2.stores[4]);
	n2.loaded(1 * S + 1, n2.assignment().load_epoch(), true);
	t = 2 * S;
	auto told2 = [&](int x, int shard, int32_t done_) {
		NodeRecord r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, make_attempt(1, -1), done_, true } };
		Msg m = record_msg(r, x);
		n2.message(++t, std::move(m));
	};
	auto pulled2 = [&](ValueName nm) {
		std::set<int> to;
		for (const auto &[x, m] : io2.sent()) {
			std::vector<ValueName> names;
			if (m.h.type == MsgKind::pull && pulled_names(m, names) && std::count(names.begin(), names.end(), nm))
				to.insert(x);
		}
		return to;
	};
	auto done2 = [&](int32_t step) { step_done(n2, ++t, 1, n2.requests().at(1).request.kv_cache().version(), step); };
	told2(2, 2, -1);
	Request q;		// a prompt of one token (step 0), then a token a step
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	Msg rq = request_msg(q, make_attempt(1, -1), 8);
	n2.message(++t, std::move(rq));
	const NodeRequest &c2 = n2.requests().at(1).request;
	CHECK(c2.computing().on() && c2.computing().step() == 0);
	io2.forget_sent();
	done2(0);
	n2.tick(t += 10 * ns_per_ms);
	CHECK(!c2.computing().on() && pulled2(ValueName{ v_token, 0, 0, 0 }).empty());
	told2(2, 2, 2);		// the last stage has done step 2: token 0 was made
	n2.tick(t += 10 * ns_per_ms);
	CHECK(pulled2(ValueName{ v_token, 0, 0, 0 }) == (std::set<int>{ 2, 8 }));	// a token's coordinators have it too
	Msg tk = make_msg(MsgKind::value, 1, 0, 0, 1);
	name_value(tk.h, ValueName{ v_token, 0, 0, 0 });
	tk.h.attempt = make_attempt(1, -1);
	tk.h.aux2 = 1;
	tk.h.src = 2;
	tk.data.resize(4);
	const int32_t tok0 = 9;
	memcpy(tk.data.data(), &tok0, 4);
	n2.message(++t, std::move(tk));
	CHECK(c2.computing().on() && c2.computing().step() == 1);
	io2.forget_sent();
	done2(1);		// token 1 was made too: pulled at once
	CHECK(pulled2(ValueName{ v_token, 0, 0, 1 }) == (std::set<int>{ 2, 8 }));
	auto token = [&](int32_t step) {
		Msg m = make_msg(MsgKind::value, 1, 0, step, 1);
		name_value(m.h, ValueName{ v_token, 0, 0, step });
		m.h.attempt = make_attempt(1, -1);
		m.h.aux2 = 1;
		m.h.src = 2;
		m.data.resize(4);
		memcpy(m.data.data(), &tok0, 4);
		n2.message(++t, std::move(m));
	};
	auto partial = [&](int32_t step) {	// shard 1's of step's first all-reduce, its sender at its first
		Msg m = make_msg(MsgKind::value, 1, 0, step, 1);
		name_value(m.h, ValueName{ v_partial, 0, 1, step });
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.h.aux = 1;
		m.h.T = 1;
		m.data = { 1 };
		n2.message(++t, std::move(m));
	};
	token(1);
	done2(2);
	token(2);
	io2.forget_sent();
	done2(3);		// token 3: nobody said it was made
	partial(3);		// a node of this stage at step 3: it had token 2, not 3
	n2.tick(t += 10 * ns_per_ms);
	CHECK(c2.kv_cache().done() == 3 && pulled2(ValueName{ v_token, 0, 0, 3 }).empty());
	n2.tick(t += ms_ns(set2.ask_after_ms));
	CHECK(pulled2(ValueName{ v_token, 0, 0, 3 }) == (std::set<int>{ 2, 8 }));	// after the wait (woken for it, a little before)
	const uint64_t asked_at = io2.sent_at((size_t)(std::find_if(io2.sent().begin(), io2.sent().end(), [](const auto &x) {
					     std::vector<ValueName> names;
					     return x.second.h.type == MsgKind::pull && pulled_names(x.second, names) &&
						    std::count(names.begin(), names.end(), ValueName{ v_token, 0, 0, 3 });
				     }) - io2.sent().begin()));	// when it asked
	io2.forget_sent();
	const uint64_t at_once = n2.counts().pulls_at_once;
	// a node of this stage at step 4: it had token 3, made. The nodes asked, before that was known, have not
	// answered yet: each is asked again once it has answered, or once its answer is overdue (missing_timeout_ms and a
	// round trip, twice trip_ms: none came from it before)
	partial(4);
	CHECK(pulled2(ValueName{ v_token, 0, 0, 3 }).empty() && n2.counts().pulls_at_once == at_once + 1);
	auto no2 = [&](int x, int shard, int32_t done_, ValueName nm) {
		NodeRecord r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, make_attempt(1, -1), done_, true } };
		Msg m = record_msg(r, x, rec_no);
		m.h.request_id = 1;
		m.data = record_data(r, { nm });
		n2.message(++t, std::move(m));
	};
	no2(2, 2, 2, ValueName{ v_token, 0, 0, 3 });
	n2.tick(t += 10 * ns_per_ms);
	CHECK(pulled2(ValueName{ v_token, 0, 0, 3 }) == (std::set<int>{ 2 }));
	io2.forget_sent();
	// node 2 answered at once: asked again since, its answer is overdue missing_timeout_ms (and as long as its answer
	// took) after; node 8's, none of whose answers came, missing_timeout_ms and a round trip after the first question
	const uint64_t overdue = asked_at + ms_ns(set2.missing_timeout_ms) + 2 * ms_ns(set2.trip_ms);
	n2.tick(t = overdue - 1);
	CHECK(pulled2(ValueName{ v_token, 0, 0, 3 }) == (std::set<int>{ 2 }));
	io2.forget_sent();
	n2.tick(t = overdue);
	CHECK(pulled2(ValueName{ v_token, 0, 0, 3 }) == (std::set<int>{ 8 }));
	io2.forget_sent();
	no2(2, 2, 2, ValueName{ v_token, 0, 0, 3 });	// it has not, asked since: a poll period before the next question
	partial(4);
	n2.tick(t += 10 * ns_per_ms);
	CHECK(pulled2(ValueName{ v_token, 0, 0, 3 }).empty());
	CHECK(!io2.logged("WRONG"));
}

// A node that comes to a step that stopped half done (its shard was empty) waits once, at the
// first all-reduce; what it is given then says how far the stage is in the step, and the all-reduces before
// that are pulled at once. Node 8 on shard 2 (stage 1 of three, with shard 3); node 3 on shard 3.
TEST(mid_step_pulled_at_once)
{
	Layout layout = ring_layout(3, 2, 12, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode n(layout, default_link, set, 8, io);
	n.start(1 * S, 1, layout.stores[8]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	uint64_t t = 2 * S;
	uint32_t counter = 0;
	auto told = [&](int x, int shard, int32_t done) {
		NodeRecord r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, make_attempt(1, -1), done, true } };
		n.message(++t, record_msg(r, x));
	};
	auto value = [&](ValueName nm, std::vector<char> d, int32_t allreduces = 0, int from = 3) {
		Msg m = make_msg(MsgKind::value, 1, 0, nm.step, 1);
		name_value(m.h, nm);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = from;
		m.h.pos = nm.step;
		m.h.T = 1;
		m.h.aux = allreduces;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	auto pulled = [&](ValueName nm) {
		std::set<int> to;
		for (const auto &[x, m] : io.sent()) {
			std::vector<ValueName> names;
			if (m.h.type == MsgKind::pull && pulled_names(m, names) && std::count(names.begin(), names.end(), nm))
				to.insert(x);
		}
		return to;
	};
	auto partial = [](uint8_t allreduce) { return ValueName{ v_partial, allreduce, 3, 0 }; };
	auto sum = [](uint8_t allreduce) { return ValueName{ v_sum, allreduce, 1, 0 }; };
	told(0, 0, -1);
	told(3, 3, -1);
	WireWriter w;	// stage 0's output of step 0: M, last, the token, the bytes
	w.put<int32_t>(1);
	w.put<int32_t>(7);
	w.put<int32_t>(5);
	w.put<int32_t>(0);
	value(ValueName{ v_hidden, 0, 0, 0 }, w.d, -1, 0);
	for (int q : { 0, 1 })	// and the handoff's partial sums, from stage 0's two shards
		value(ValueName{ v_partial, handoff_allreduce, q, 0 }, { 1, 1, 1, 1 }, -1, q);
	const RequestDelivery &d = n.requests().at(1);
	const NodeRequest &c = d.request;
	CHECK(c.computing().on() && c.computing().step() == 0);
	// all-reduce 0: nothing says the partial sum was made; pulled after the wait. Node 3 has the sum of the
	// handoff and of the first three all-reduces (four, in the order a step passes them): it gives all-reduce 0's,
	// and says so
	io.forget_sent();
	n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3 });
	n.tick(t += 10 * ns_per_ms);
	CHECK(pulled(partial(0)).empty());
	n.tick(t += ms_ns(set.missing_timeout_ms) + 30 * ns_per_ms);
	CHECK(pulled(partial(0)) == std::set<int>{ 3 });
	value(sum(0), { 7, 0, 0, 0, 0, 0, 0, 0 }, 4);
	CHECK(io.sums.size() == 1 && c.computing().has_sum(0) && !c.computing().has_sum(1) && d.arrivals.told_step() == 0 && d.arrivals.told_allreduces() == 4);
	// all-reduces 1 and 2: pulled at once, as its partial sum goes out
	for (uint8_t s = 1; s <= 2; s++) {
		io.forget_sent();
		n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, s, { 3 });
		CHECK(pulled(partial(s)) == std::set<int>{ 3 });
		value(sum(s), { 7, 0, 0, 0, 0, 0, 0, 0 }, 4);
		CHECK(c.computing().has_sum(s) && !c.computing().has_sum(s + 1));
	}
	// all-reduce 3: the stage's latest; waited for
	io.forget_sent();
	n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 3, { 3 });
	n.tick(t += 10 * ns_per_ms);
	CHECK(pulled(partial(3)).empty());
	// what it sends says how far it is: a partial sum of the step it computes, its all-reduces with their sum (the
	// handoff's, and all-reduces 0 to 2)
	bool says = false;
	n.tick(t += ms_ns(set.missing_timeout_ms) + 30 * ns_per_ms);
	Msg q = make_msg(MsgKind::pull, 1, 0, 0, 0);
	q.h.attempt = make_attempt(1, -1);
	q.h.src = 3;
	q.data = ask_data({ ValueName{ v_partial, 3, 2, 0 }, ValueName{ v_partial, 1, 2, 0 } });
	io.forget_sent();
	n.message(++t, std::move(q));
	for (const auto &[x, m] : io.sent())
		says = says || (x == 3 && m.h.type == MsgKind::value && name_of(m.h) == ValueName{ v_partial, 3, 2, 0 } && m.h.aux == 4);
	CHECK(says);
	CHECK(!io.logged("WRONG"));
}





