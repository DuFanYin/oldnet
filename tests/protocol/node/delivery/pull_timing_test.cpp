// Tests of when a value waited for is pulled (protocol/node/delivery/pull_timing.h): by what shows it made, lost, still coming.
#include <cstring>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace base;
using namespace protocol;

// Pull by what came: a missing piece that a later one came after is lost, and pulled at once, it alone; the missing
// pieces after every one that came are pulled once the link has been quiet for quiet_ms (until then they may be on
// their way), by a bitmap, from one node (the one its pieces came from first), and from the next when that one
// gave none; a value of which nothing came is asked about, and its pieces pulled from one node that said it has
// it, not before one that said it is on its way could have sent it; none of it came after quiet_ms and as long as
// that node's answer took, from that node once more, and from the next once none came for as long as a value not
// begun to come is waited for (ask_after_ms) and as its answer took. A value coming ahead of being waited for is
// pulled the same way: a piece of it known lost, at once, or, of a value that comes with its parity, once the parity
// came (with_parity).
void test_pulls_by_piece()
{
	const ValueName a1{ V_PARTIAL, 0, 1, 0 };
	const uint64_t q = 20 * MS;
	{
		TestBed b;
		const NodeRequest &c = b.c();
		b.n->partial_out(++b.t, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		const std::vector<Msg> vs = pieces_of(value_from(a1, { 4, 1, 1 }, 5), 2);
		const uint64_t t1 = b.t + 1;
		b.n->message(t1, Msg(vs[0]));
		CHECK(pulls_of(b.io).empty());
		b.io.out.clear();
		b.n->tick(t1 + q - 1);		// pieces came lately: the rest may be on their way
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t1 + q);
		auto p = pulls_of(b.io);	// the missing piece, from node 5 (it sent pieces of it), it alone
		CHECK(p.size() == 1 && p[0].first == 5 && p[0].second.size() == 1 && p[0].second[0].how == WANT_THESE);
		CHECK(p[0].second[0].name == a1 && p[0].second[0].wants(1) && !p[0].second[0].wants(0));
		CHECK(b.n->counts().pulled_pieces == 1 && b.n->counts().asked == 0);
		b.io.out.clear();
		b.n->tick(t1 + q + q - 1);	// pulled lately
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t1 + q + q);		// none came from node 5: from node 1
		p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 1 && p[0].second[0].how == WANT_THESE && p[0].second[0].wants(1));
		b.n->message(t1 + q + q + 1, Msg(vs[1]));
		CHECK(b.io.adds.size() == 1 && b.io.adds[0].partials[1] == (std::vector<char>{ 4, 1, 1 }));
	}
	{	// a piece came after one missing: that one is lost, pulled at once; the one after may be on its way
		TestBed b;
		const NodeRequest &c = b.c();
		b.n->partial_out(++b.t, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1, 1, 1 });
		const std::vector<Msg> vs = pieces_of(value_from(a1, { 4, 1, 1, 1, 1 }, 5), 2);
		CHECK(vs.size() == 3);
		b.io.out.clear();
		const uint64_t t1 = b.t + 1;
		b.n->message(t1, Msg(vs[1]));
		auto p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 5 && p[0].second.size() == 1 && p[0].second[0].how == WANT_THESE);
		CHECK(p[0].second[0].wants(0) && !p[0].second[0].wants(1) && !p[0].second[0].wants(2));
		CHECK(b.n->counts().pulled_pieces == 1 && b.n->counts().asked == 0);
		b.io.out.clear();
		b.n->message(t1 + 1, Msg(vs[2]));	// none lost but piece 0, pulled lately
		b.n->tick(t1 + q - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->message(t1 + q, Msg(vs[0]));
		CHECK(b.io.adds.size() == 1 && b.io.adds[0].partials[1] == (std::vector<char>{ 4, 1, 1, 1, 1 }));
	}
	{	// nothing came: asked about once the link is quiet; one says it has it, one that it is on its way
		TestBed b;
		b.told(1, 1, true);
		const NodeRequest &c = b.c();
		b.io.out.clear();
		const uint64_t t0 = b.t + 1;
		b.n->partial_out(t0, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		b.n->tick(t0 + q - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t0 + q);
		auto p = pulls_of(b.io);	// a question, to the nodes asked first that can have it: shard 1's (and 0's, its own)
		CHECK(p.size() >= 2 && b.n->counts().asked == p.size() && b.n->counts().asked_say == p.size() - 1);
		for (const auto &[x, w] : p)	// one asked for it (the first of ask_order), the others only to say
			CHECK(w.size() == 1 && w[0].how == (x == c.values.asked_of(b.n->membership().roles().group(a1)) ? WANT_ASK : WANT_SAY) && w[0].name == a1);
		b.t = t0 + q + 30 * MS - 1;	// the answers 30 ms after the questions
		b.said(5, { a1 }, NAME_HAVE, 1);
		b.said(1, { a1 }, NAME_COMING, 51);	// node 1 (it pushes shard 1's partial sums): on its way, for 50 ms more at most
		CHECK(c.values.reply(a1, 1) == COMING && c.values.reply(a1, 5) == HAS);
		b.io.out.clear();
		const uint64_t t2 = b.t;
		b.t = t2 + 40 * MS;
		b.said(5, { a1 }, NAME_HAVE, 1);	// a record of node 5's not pulled for: no answer's time
		CHECK(c.asked.answer_time(5) == 30 * MS);
		b.n->tick(t2 + 50 * MS + q - 10);	// node 1's may still come
		CHECK(pulls_of(b.io).empty());
		const uint64_t t3 = t2 + 50 * MS + q + 1;
		b.n->tick(t3);	// all of it, from node 5: it has it, and does not push shard 1's
		p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 5 && p[0].second.size() == 1 && p[0].second[0].how == WANT_ALL && p[0].second[0].name == a1);
		// none of it came after quiet_ms and as long as node 5's answer took: the pull may have been lost, from
		// node 5 once more
		b.io.out.clear();
		const uint64_t t4 = t3 + q + 30 * MS;
		b.n->tick(t4 - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t4);
		p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 5 && p[0].second.size() == 1 && p[0].second[0].how == WANT_ALL && p[0].second[0].name == a1);
		// none after that either, in as long again: node 5 is gone, or busier than its last answer showed: from
		// node 1, not after a fixed time
		b.io.out.clear();
		b.n->tick(t4 + q + 30 * MS - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t4 + q + 30 * MS);
		p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 1 && p[0].second.size() == 1 && p[0].second[0].how == WANT_ALL && p[0].second[0].name == a1);
		// node 1's pieces: how long its answer took, kept for the next wait
		Msg v = value_from(a1, { 4, 1, 1 }, 1);
		b.n->message(t4 + q + 30 * MS + 12 * MS, std::move(v));
		CHECK(c.asked.answer_time(1) == 12 * MS && !c.asked.pulled(1));
	}
	for (int lost : { 1, 2 }) {	// node 6 (stage 1) waits for H(0, 0); H(0, 1) comes ahead, from node 4 alone, with
					// its parity: its first piece lost, the parity puts it together; its first two, they
					// are pulled when the parity came
		TestBed b(6);
		const NodeRequest &c = b.c();
		const ValueName h0{ V_HIDDEN, 0, 0, 0 }, h1{ V_HIDDEN, 0, 0, 1 };
		CHECK(std::count(c.wait.values().begin(), c.wait.values().end(), h0) == 1 && !std::count(c.wait.values().begin(), c.wait.values().end(), h1));
		const std::vector<Msg> vs = pieces_of(value_from(h1, { 1, 2, 3, 4, 5, 6 }, 4), 2);
		b.io.out.clear();
		for (int i = lost; i < 3; i++)
			b.n->message(++b.t, Msg(vs[i]));
		CHECK(pulls_of(b.io).empty() && c.values.coming(h1));
		b.n->message(++b.t, parity_of(vs, 2));
		const auto p = pulls_of(b.io);
		if (lost == 1)
			CHECK(p.empty() && !c.values.coming(h1));
		else
			CHECK(p.size() == 1 && p[0].first == 4 && p[0].second.size() == 1 && p[0].second[0].name == h1 && p[0].second[0].wants(0) &&
			      p[0].second[0].wants(1) && !p[0].second[0].wants(2));
	}
}

// Of a value that comes with its parity (with_parity: node 2 alone pushes shard 2's partial sums to node 6), a piece
// lost by what came after it is not pulled before the parity came, which puts one piece together (how 0: none
// pulled); two lost, they are pulled when it came (how 1); the parity lost too, quiet_ms after the value's last piece
// came, the node woken then (reached): the link quiet (how 2), or not, another value's pieces coming (how 3)
void test_parity_awaited()
{
	const ValueName a2{ V_PARTIAL, 0, 2, 0 };
	for (int how : { 0, 1, 2, 3 }) {
		TestBed b(6, {}, 3);
		b.told(2, 2, true);
		Node &n = *b.n;
		const NodeRequest &c = b.c();
		uint64_t t = b.t + 1;
		n.partial_out(t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		const std::vector<Msg> twos = pieces_of(value_from(a2, { 4, 1, 1, 1, 1, 1, 1, 1, 1 }, 2), 2);
		CHECK(twos.size() == 5 && n.pushing().with_parity(c, a2, 2, 6));
		auto pulled = [&](PullItem &got) {
			for (const auto &[x, ws] : pulls_of(b.io))
				for (const PullItem &w : ws)
					if (w.name == a2 && x == 2) {
						got = w;
						return true;
					}
			return false;
		};
		b.io.out.clear();
		PullItem w;
		n.message(t += MS, Msg(twos[0]));
		n.message(t += MS, Msg(twos[2]));	// piece 1 lost
		n.message(t += MS, Msg(twos[3]));
		if (how != 1)
			n.message(t += MS, Msg(twos[4]));
		CHECK(!pulled(w) && c.values.coming(a2) && c.values.coming_of(a2)->lost() == (how == 1 ? 1 : 1));
		if (how >= 2) {
			const uint64_t due = t + ms_ns(b.set.quiet_ms);
			const std::vector<Msg> other = pieces_of(value_from(ValueName{ V_PARTIAL, 1, 1, 0 }, std::vector<char>(40, 1), 1), 2);
			for (size_t i = 0; how == 3 && i < 6; i++)	// the link not quiet
				n.message(t + (i + 1) * 3 * MS, Msg(other[i]));
			b.io.wakes.clear();
			n.tick(due - 1);
			CHECK(!pulled(w) && std::find(b.io.wakes.begin(), b.io.wakes.end(), due) != b.io.wakes.end());
			n.woken(due);
			CHECK(pulled(w) && w.how == WANT_THESE && w.wants(1) && !w.wants(0) && !w.wants(4));
			CHECK((how == 3) == (n.down().quiet_at() > due));
			continue;
		}
		n.message(t += MS, parity_of(twos, 2));
		if (how == 0)
			CHECK(!pulled(w) && !c.values.coming(a2));
		else
			CHECK(pulled(w) && w.how == WANT_THESE && w.wants(1) && w.wants(4) && !w.wants(0) && !w.wants(2) && !w.wants(3));
	}
}

// A value lost is found by what comes after it from the node that sends it (the making order): node 6 (shard 0) waits at
// all-reduce 0 for shard 1's and shard 2's partial sums; shard 2's come piece by piece (the link is not quiet), shard 1's
// does not (how 0: nothing of it; how 1: its first piece of two). A partial sum of all-reduce 1 from node 7 (shard 1, not
// its pusher) shows shard 1's of all-reduce 0 made, nothing more: none is pulled. The same from node 1, shard 1's pusher,
// shows that node 1 sent it before: it is lost, and pulled from node 1 at once, whole or its missing piece. Passed on by
// another node (how 2), it shows nothing: another path, in no order with node 1's own.
void test_lost_by_order()
{
	for (int how : { 0, 1, 2 }) {
		TestBed b(6, {}, 3);
		b.told(2, 2, true);
		b.told(7, 1, true);
		Node &n = *b.n;
		const NodeRequest &c = b.c();
		const ValueName a1{ V_PARTIAL, 0, 1, 0 }, a2{ V_PARTIAL, 0, 2, 0 }, later{ V_PARTIAL, 1, 1, 0 };
		uint64_t t = b.t + 1;
		n.partial_out(t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		const std::vector<Msg> twos = pieces_of(value_from(a2, { 4, 1, 1, 1, 1, 1, 1, 1, 1 }, 2), 2);
		const std::vector<Msg> ones = pieces_of(value_from(a1, { 4, 1, 1, 1 }, 1), 2);
		CHECK(twos.size() == 5 && ones.size() == 2);
		if (how == 1)
			n.message(t += MS, Msg(ones[0]));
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
		n.message(t += MS, Msg(twos[0]));
		b.io.out.clear();
		n.message(t += MS, value_from(later, { 5, 1 }, 7));
		n.tick(t += MS);
		CHECK(n.pull_timing().made(c, a1) && !asked() && c.wait.values() == (std::vector<ValueName>{ a1, a2 }));
		n.message(t += MS, Msg(twos[1]));
		if (how == 2) {
			Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
			w.h.src = 9;
			w.h.pos = 6;
			w.data = pack_inner(value_from(later, { 5, 1 }, 1));
			n.message(t += MS, std::move(w));
		} else
			n.message(t += MS, value_from(later, { 5, 1 }, 1));
		CHECK(t - b.t < (uint64_t)ms_ns(b.set.quiet_ms) && t < n.down().quiet_at());
		if (how == 2) {
			CHECK(!asked() && n.counts().lost_by_order == 0);
			continue;
		}
		PullItem w;
		CHECK(pulled(w) && n.counts().lost_by_order == 1);
		if (how == 0)
			CHECK(w.how == WANT_ALL);
		else
			CHECK(w.how == WANT_THESE && w.count == 2 && !w.wants(0) && w.wants(1));
	}
}

// A value of which nothing came is lost once its pusher says straight that it has it, none of it on its way (its push to
// this node, if any, left before its answer, and one node's datagrams to another keep their order): node 4 (shard 0)
// waits at all-reduce 0 for shard 1's partial sum, which node 1 pushes. Node 5's of all-reduce 1 (shard 1, not its
// pusher) shows it made, and keeps the link from being quiet: node 4 asks nodes 0, 1 and 5, node 5 for it (heard
// lately). Node 1 says it has it (how 0), then node 5: pulled whole at once, though node 0 has not answered and the
// link is not quiet. Passed on by another node (how 1), node 1's answer shows nothing (another path); nor does node 5's
// alone (how 2: it does not push it): pulled once the link is quiet, as before.
void test_lost_by_answer()
{
	for (int how : { 0, 1, 2 }) {
		TestBed b;
		Node &n = *b.n;
		const NodeRequest &c = b.c();
		const ValueName a1{ V_PARTIAL, 0, 1, 0 }, later{ V_PARTIAL, 1, 1, 0 };
		CHECK(pusher_of(c, 1, a1, n.membership().facts()) && !pusher_of(c, 5, a1, n.membership().facts()));
		uint64_t t = b.t + 1;
		n.partial_out(t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		b.io.out.clear();
		n.message(t += MS, value_from(later, { 5, 1 }, 5));
		std::set<int> asked;
		for (const auto &[x, ws] : pulls_of(b.io))
			for (const PullItem &w : ws)
				if (w.name == a1)
					asked.insert(x);
		CHECK(n.pull_timing().made(c, a1) && c.wait.values() == std::vector<ValueName>{ a1 } && asked == (std::set<int>{ 0, 1, 5 }));
		CHECK(c.values.asked_of(n.membership().roles().group(a1)) == 5);
		b.io.out.clear();
		b.t = t + MS;
		if (how == 0)
			b.said(1, { a1 }, NAME_HAVE, 1);
		else if (how == 1) {
			Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
			w.h.src = 2;
			w.h.pos = 4;
			w.data = pack_inner(b.said_msg(1, { a1 }, NAME_HAVE, 1));
			n.message(++b.t, std::move(w));
		}
		CHECK(pulls_of(b.io).empty() && n.pull_timing().sender_passed(c, a1) == (how == 0 ? 1 : -1));	// node 5's answer awaited
		b.said(5, { a1 }, NAME_HAVE, 1);
		CHECK(c.values.reply(a1, 5) == HAS && c.asked.pulled(0) && b.t < n.down().quiet_at());
		auto pulled = [&] {
			const auto p = pulls_of(b.io);
			return p.size() == 1 && p[0].second.size() == 1 && p[0].second[0].name == a1 && p[0].second[0].how == WANT_ALL;
		};
		if (how == 0) {
			CHECK(pulled());
			continue;
		}
		CHECK(pulls_of(b.io).empty());
		n.tick(n.down().quiet_at() - 1);
		CHECK(pulls_of(b.io).empty());
		n.tick(n.down().quiet_at());
		CHECK(pulled());
	}
}

// What shows a value lost may be in hand as a wait begins: the value is pulled then, not at the next tick. Node 6
// (shard 0) waits at all-reduce 0 for shard 1's and shard 2's partial sums. Node 1, shard 1's pusher, sends its partial
// sum of all-reduce 1 before node 6 has made its own: node 1 passed shard 1's of all-reduce 0, which did not come. As
// node 6 begins to wait, that is pulled whole from node 1 at once; shard 2's, which nothing shows lost, is not pulled
// by piece; the link is not quiet.
void test_lost_before_the_wait()
{
	TestBed b(6, {}, 3);
	b.told(2, 2, true);
	b.told(7, 1, true);
	Node &n = *b.n;
	const NodeRequest &c = b.c();
	const ValueName a1{ V_PARTIAL, 0, 1, 0 }, later{ V_PARTIAL, 1, 1, 0 };
	n.message(++b.t, value_from(later, { 5, 1 }, 1));
	CHECK(c.computing.on() && c.wait.values().empty() && n.pull_timing().sender_passed(c, a1) == 1);
	b.io.out.clear();
	n.partial_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
	CHECK(c.wait.values() == (std::vector<ValueName>{ a1, ValueName{ V_PARTIAL, 0, 2, 0 } }));
	std::vector<std::tuple<int, ValueName, uint16_t>> by_piece;	// the pulls by piece sent (not the asks)
	for (const auto &[x, ws] : pulls_of(b.io))
		for (const PullItem &w : ws)
			if (w.how == WANT_ALL || w.how == WANT_THESE)
				by_piece.push_back({ x, w.name, w.how });
	CHECK(by_piece == (std::vector<std::tuple<int, ValueName, uint16_t>>{ { 1, a1, WANT_ALL } }) && b.t < n.down().quiet_at());
}

// A value made long ago is pulled as soon as it is waited for; one at the front after the
// wait, and again at once (once) when a node of the stage tells of the next step, having had it. Node 8 on
// shard 2 (stage 1 of three, with shard 3); node 0 on shard 0 makes its input, node 3 on shard 3 the other
// partial sum of each all-reduce.
void test_made_pulled_at_once()
{
	Layout lay = ring_layout(3, 2, 12, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 8, io, io);
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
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
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, nm.step, 1);
		name_value(m.h, nm);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = from;
		m.h.pos = pos;
		m.h.T = 1;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	auto hidden_in = [&](int32_t step) {	// stage 0's output of a step: M, last, the token, the bytes
		WireWriter w;
		w.put<int32_t>(1);
		w.put<int32_t>(7);
		w.put<int32_t>(5);
		w.put<int32_t>(0);
		value(0, ValueName{ V_HIDDEN, 0, 0, step }, w.d, step);
	};
	// pulled that name now, and from whom
	auto pulled = [&](ValueName nm) {
		std::set<int> to;
		for (const auto &[x, m] : io.out) {
			std::vector<ValueName> names;
			if (m.h.type == K_PULL && pulled_names(m, names) && std::count(names.begin(), names.end(), nm))
				to.insert(x);
		}
		return to;
	};
	auto done = [&](int32_t step) {
		StepResult d;
		d.hidden = { 1 };
		n.done(++t, n.membership().load_epoch(), 1, n.requests().at(1).state.version(), step, std::move(d));
	};
	told(0, 0, -1);
	told(3, 3, -1);
	hidden_in(0);
	const NodeRequest &c = n.requests().at(1);
	CHECK(c.computing.on() && c.computing.step() == 0);
	// at the front: the other shard's partial sum is on its way; not pulled before the wait
	io.out.clear();
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3 });
	n.tick(t += 10 * MS);
	CHECK(pulled(ValueName{ V_PARTIAL, 0, 3, 0 }).empty());
	// node 3 says it has done step 2: the partial sum was made; pulled at the next tick, not after the wait
	CHECK(n.counts().pulls == 0 && n.counts().pulls_at_once == 0);
	told(3, 3, 2);
	n.tick(t += 10 * MS);
	CHECK(pulled(ValueName{ V_PARTIAL, 0, 3, 0 }) == std::set<int>{ 3 });
	CHECK(n.counts().pulls == 1 && n.counts().pulls_at_once == 1 && n.counts().pulled_partials == 1 && n.counts().pulled_inputs == 0);
	value(3, ValueName{ V_PARTIAL, 0, 3, 0 }, { 4 }, 0);
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 1 && c.computing.allreduces_done() == 1);
	// the next all-reduce: pulled at once, as the partial sum goes out
	io.out.clear();
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 1, { 3 });
	CHECK(pulled(ValueName{ V_PARTIAL, 1, 3, 0 }) == std::set<int>{ 3 });
	CHECK(n.counts().pulls_at_once == 2 && n.counts().pulled_partials == 2);
	value(3, ValueName{ V_PARTIAL, 1, 3, 0 }, { 4 }, 0);
	// the step done: the next one's input, made long ago, pulled at once from the node that makes it
	io.out.clear();
	done(0);
	CHECK(!c.computing.on() && pulled(ValueName{ V_HIDDEN, 0, 0, 1 }) == std::set<int>{ 0 });
	CHECK(n.counts().pulls_at_once == 3 && n.counts().pulled_inputs == 1 && n.counts().pulled_partials == 2);
	hidden_in(1);
	done(1);
	hidden_in(2);
	io.out.clear();
	done(2);
	// step 3 is beyond what anyone said: its input is waited for
	CHECK(c.state.done() == 2 && pulled(ValueName{ V_HIDDEN, 0, 0, 3 }).empty());
	n.tick(t += 10 * MS);
	CHECK(pulled(ValueName{ V_HIDDEN, 0, 0, 3 }).empty());
	const NodeCounts was = n.counts();
	n.tick(t += ms_ns(set.ask_after_ms) + 30 * MS);
	CHECK(pulled(ValueName{ V_HIDDEN, 0, 0, 3 }) == std::set<int>{ 0 });
	CHECK(n.counts().pulls == was.pulls + 1 && n.counts().pulled_inputs == was.pulled_inputs + 1 &&
	      n.counts().pulls_at_once == was.pulls_at_once);	// after the wait, not at once
	CHECK(!io.logged("WRONG"));

	// A token too: node 4 on shard 0 (stage 0 of two), node 2 on shard 2 makes the tokens.
	Layout lay2 = ring_layout(2, 2, 8, 2, 0);
	Settings set2 = settings_for_tests();
	set2.assign_guard = false;
	FakeIo io2;
	Node n2(lay2, default_link, set2, 4, io2, io2);
	n2.start(1 * S, 1, lay2.stores[4]);
	n2.loaded(1 * S + 1, n2.membership().load_epoch(), true);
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
		for (const auto &[x, m] : io2.out) {
			std::vector<ValueName> names;
			if (m.h.type == K_PULL && pulled_names(m, names) && std::count(names.begin(), names.end(), nm))
				to.insert(x);
		}
		return to;
	};
	auto done2 = [&](int32_t step) {
		StepResult d;
		d.hidden = { 1 };
		n2.done(++t, n2.membership().load_epoch(), 1, n2.requests().at(1).state.version(), step, std::move(d));
	};
	told2(2, 2, -1);
	Request q;		// a prompt of one token (step 0), then a token a step
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	Msg rq = request_msg(q, make_attempt(1, -1), 8);
	n2.message(++t, std::move(rq));
	const NodeRequest &c2 = n2.requests().at(1);
	CHECK(c2.computing.on() && c2.computing.step() == 0);
	io2.out.clear();
	done2(0);
	n2.tick(t += 10 * MS);
	CHECK(!c2.computing.on() && pulled2(ValueName{ V_TOKEN, 0, 0, 0 }).empty());
	told2(2, 2, 2);		// the last stage has done step 2: token 0 was made
	n2.tick(t += 10 * MS);
	CHECK(pulled2(ValueName{ V_TOKEN, 0, 0, 0 }) == (std::set<int>{ 2, 8 }));	// a token's clients have it too
	Msg tk = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
	name_value(tk.h, ValueName{ V_TOKEN, 0, 0, 0 });
	tk.h.attempt = make_attempt(1, -1);
	tk.h.aux2 = 1;
	tk.h.src = 2;
	tk.data.resize(4);
	const int32_t tok0 = 9;
	memcpy(tk.data.data(), &tok0, 4);
	n2.message(++t, std::move(tk));
	CHECK(c2.computing.on() && c2.computing.step() == 1);
	io2.out.clear();
	done2(1);		// token 1 was made too: pulled at once
	CHECK(pulled2(ValueName{ V_TOKEN, 0, 0, 1 }) == (std::set<int>{ 2, 8 }));
	auto token = [&](int32_t step) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, step, 1);
		name_value(m.h, ValueName{ V_TOKEN, 0, 0, step });
		m.h.attempt = make_attempt(1, -1);
		m.h.aux2 = 1;
		m.h.src = 2;
		m.data.resize(4);
		memcpy(m.data.data(), &tok0, 4);
		n2.message(++t, std::move(m));
	};
	auto partial = [&](int32_t step) {	// shard 1's of step's first all-reduce, its sender at its first
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, step, 1);
		name_value(m.h, ValueName{ V_PARTIAL, 0, 1, step });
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
	io2.out.clear();
	done2(3);		// token 3: nobody said it was made
	partial(3);		// a node of this stage at step 3: it had token 2, not 3
	n2.tick(t += 10 * MS);
	CHECK(c2.state.done() == 3 && pulled2(ValueName{ V_TOKEN, 0, 0, 3 }).empty());
	n2.tick(t += ms_ns(set2.ask_after_ms));
	CHECK(pulled2(ValueName{ V_TOKEN, 0, 0, 3 }) == (std::set<int>{ 2, 8 }));	// after the wait
	io2.out.clear();
	const uint64_t at_once = n2.counts().pulls_at_once;
	// a node of this stage at step 4: it had token 3, made. The nodes asked, before that was known, have not
	// answered yet: each is asked again once it has answered, or once its answer is overdue (quiet_ms: none came
	// from it before)
	partial(4);
	CHECK(pulled2(ValueName{ V_TOKEN, 0, 0, 3 }).empty() && n2.counts().pulls_at_once == at_once + 1);
	auto no2 = [&](int x, int shard, int32_t done_, ValueName nm) {
		NodeRecord r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, make_attempt(1, -1), done_, true } };
		Msg m = record_msg(r, x, REC_NO);
		m.h.req_id = 1;
		m.data = record_data(r, { nm });
		n2.message(++t, std::move(m));
	};
	no2(2, 2, 2, ValueName{ V_TOKEN, 0, 0, 3 });
	n2.tick(t += 10 * MS);
	CHECK(pulled2(ValueName{ V_TOKEN, 0, 0, 3 }) == (std::set<int>{ 2 }));
	io2.out.clear();
	n2.tick(t += 11 * MS);
	CHECK(pulled2(ValueName{ V_TOKEN, 0, 0, 3 }) == (std::set<int>{ 8 }));
	io2.out.clear();
	no2(2, 2, 2, ValueName{ V_TOKEN, 0, 0, 3 });	// it has not, asked since: a poll period before the next question
	partial(4);
	n2.tick(t += 10 * MS);
	CHECK(pulled2(ValueName{ V_TOKEN, 0, 0, 3 }).empty());
	CHECK(!io2.logged("WRONG"));
}

// In several domains a value that goes by multicast is known made by what shows that a node pushing it here made it,
// and only so: another domain's copy of its shard, or a node of a later stage, having done the step is no evidence
// (they push it to their own domains), and it is not pulled at once; its pusher here having done it is. Node 8 on
// shard 2 (stage 1 of three, with shard 3), one replica a domain: nodes 0-5 in domain 0, 6-11 in domain 1; shard
// 3's partial sum is made by node 3 (domain 0) and node 9 (domain 1, its pusher here).
void test_made_by_own_pushers()
{
	Layout lay = ring_layout(3, 2, 12, 2, 0);
	lay.set_domains({ 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1 });
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 8, io, io);
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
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
	auto pulled = [&](ValueName nm) {
		std::set<int> to;
		for (const auto &[x, m] : io.out) {
			std::vector<ValueName> names;
			if (m.h.type == K_PULL && pulled_names(m, names) && std::count(names.begin(), names.end(), nm))
				to.insert(x);
		}
		return to;
	};
	for (int x : { 0, 3, 9, 4, 10 })
		told(x, x % lay.S, -1);
	WireWriter w;	// stage 0's output of step 0: M, last, the token, the bytes
	w.put<int32_t>(1);
	w.put<int32_t>(7);
	w.put<int32_t>(5);
	w.put<int32_t>(0);
	Msg h = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
	name_value(h.h, ValueName{ V_HIDDEN, 0, 0, 0 });
	h.h.attempt = make_attempt(1, -1);
	h.h.src = 0;
	h.h.T = 1;
	h.data = w.d;
	n.message(++t, std::move(h));
	const NodeRequest &c = n.requests().at(1);
	CHECK(c.computing.on() && c.computing.step() == 0);
	const ValueName other{ V_PARTIAL, 0, 3, 0 };
	CHECK(lay.several_domains() && n.membership().roles().multicast(other));
	io.out.clear();
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3 });
	told(3, 3, 2);	// the other domain's copy
	told(4, 4, 2);	// a later stage, either domain
	told(10, 4, 2);
	n.tick(t += 5 * MS);
	CHECK(pulled(other).empty() && n.counts().pulls == 0 && n.counts().pulls_at_once == 0);
	told(9, 3, 2);	// its pusher here
	n.tick(t += 5 * MS);
	CHECK(pulled(other).count(9) && n.counts().pulls_at_once == 1);
	CHECK(!io.logged("WRONG"));
}

// A node that comes to a step that stopped half done (its shard was empty) waits once, at the
// first all-reduce; what it is given then says how far the stage is in the step, and the all-reduces before
// that are pulled at once. Node 8 on shard 2 (stage 1 of three, with shard 3); node 3 on shard 3.
void test_mid_step_pulled_at_once()
{
	Layout lay = ring_layout(3, 2, 12, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 8, io, io);
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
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
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, nm.step, 1);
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
		for (const auto &[x, m] : io.out) {
			std::vector<ValueName> names;
			if (m.h.type == K_PULL && pulled_names(m, names) && std::count(names.begin(), names.end(), nm))
				to.insert(x);
		}
		return to;
	};
	auto partial = [](uint8_t allreduce) { return ValueName{ V_PARTIAL, allreduce, 3, 0 }; };
	auto sum = [](uint8_t allreduce) { return ValueName{ V_SUM, allreduce, 1, 0 }; };
	told(0, 0, -1);
	told(3, 3, -1);
	WireWriter w;	// stage 0's output of step 0: M, last, the token, the bytes
	w.put<int32_t>(1);
	w.put<int32_t>(7);
	w.put<int32_t>(5);
	w.put<int32_t>(0);
	value(ValueName{ V_HIDDEN, 0, 0, 0 }, w.d, -1, 0);
	const NodeRequest &c = n.requests().at(1);
	CHECK(c.computing.on() && c.computing.step() == 0);
	// all-reduce 0: nothing says the partial sum was made; pulled after the wait. Node 3 has the sum of the
	// first three all-reduces: it gives all-reduce 0's, and says so
	io.out.clear();
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3 });
	n.tick(t += 10 * MS);
	CHECK(pulled(partial(0)).empty());
	n.tick(t += ms_ns(set.quiet_ms) + 30 * MS);
	CHECK(pulled(partial(0)) == std::set<int>{ 3 });
	value(sum(0), { 7, 0, 0, 0, 0, 0, 0, 0 }, 3);
	CHECK(io.sums.size() == 1 && c.computing.allreduces_done() == 1 && c.arrivals.told_step() == 0 && c.arrivals.told_allreduces() == 3);
	// all-reduces 1 and 2: pulled at once, as its partial sum goes out
	for (uint8_t s = 1; s <= 2; s++) {
		io.out.clear();
		n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, s, { 3 });
		CHECK(pulled(partial(s)) == std::set<int>{ 3 });
		value(sum(s), { 7, 0, 0, 0, 0, 0, 0, 0 }, 3);
		CHECK(c.computing.allreduces_done() == s + 1);
	}
	// all-reduce 3: the stage's front; waited for
	io.out.clear();
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 3, { 3 });
	n.tick(t += 10 * MS);
	CHECK(pulled(partial(3)).empty());
	// what it sends says how far it is: a partial sum of the step it computes, its all-reduces with their sum
	bool says = false;
	n.tick(t += ms_ns(set.quiet_ms) + 30 * MS);
	Msg q = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
	q.h.attempt = make_attempt(1, -1);
	q.h.src = 3;
	q.data = ask_data({ ValueName{ V_PARTIAL, 3, 2, 0 }, ValueName{ V_PARTIAL, 1, 2, 0 } });
	io.out.clear();
	n.message(++t, std::move(q));
	for (const auto &[x, m] : io.out)
		says = says || (x == 3 && m.h.type == K_VALUE && name_of(m.h) == ValueName{ V_PARTIAL, 3, 2, 0 } && m.h.aux == 3);
	CHECK(says);
	CHECK(!io.logged("WRONG"));
}
