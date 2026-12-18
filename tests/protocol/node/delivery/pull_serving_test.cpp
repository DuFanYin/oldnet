// Tests of answering a pull, and giving a whole state (protocol/node/delivery/pull_serving.h).
#include <cstring>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace base;
using namespace protocol;

// The node pulled from: a value larger than a datagram asked about is said to be here, not given; one wanted all,
// or by piece, is given, the pieces wanted alone; one on its way (not yet off this node's link up) is said to be
// coming, not sent again
void test_give_by_piece()
{
	TestBed b(5);
	const NodeRequest &c = b.c();
	b.n->partial_out(++b.t, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 4, 1, 1 });	// node 5: shard 1's, not pushed
	const ValueName a1{ V_PARTIAL, 0, 1, 0 };
	b.io.out.clear();
	b.n->message(++b.t, pull_from({ want(a1, WANT_ASK) }, 4, 0));
	const ValueName have{ (uint8_t)(V_PARTIAL | NAME_HAVE), 0, 1, 0 }, coming{ (uint8_t)(V_PARTIAL | NAME_COMING), 0, 1, 0 };
	CHECK(b.io.out.size() == 1 && said_to(b.io, 4) == std::vector<ValueName>(1, have));
	b.io.out.clear();
	b.n->message(++b.t, pull_from({ want(a1, WANT_ALL) }, 4, 0));
	CHECK(b.io.out.size() == 2 && b.io.out[0].first == 4 && b.io.out[0].second.h.part == (2u << 16) &&
	      b.io.out[1].second.data == std::vector<char>{ 1 } && b.n->counts().answered == 1 && b.n->counts().answered_bytes == 3);
	b.io.out.clear();
	b.n->message(++b.t, pull_from({ want(a1, WANT_ALL) }, 4, 0));	// what it sent has not left its link yet
	CHECK(said_to(b.io, 4) == std::vector<ValueName>(1, coming));
	PullItem these = want(a1, WANT_THESE);
	these.count = 2;
	these.pieces = { 2 };
	b.io.out.clear();
	b.t += S;
	b.n->message(b.t, pull_from({ these }, 0, 0));
	CHECK(b.io.out.size() == 1 && b.io.out[0].first == 0 && b.io.out[0].second.h.part == (2u << 16 | 1));
	CHECK(b.n->counts().repaired == 1 && b.n->counts().repaired_bytes == 1);
	// shard 0's partial sum in, the sum made: node 5's own partial sum is kept with it; the pieces of it wanted
	// are given as pieces of it, not the sum whole; wanted whole, the sum (it stands for both)
	for (Msg &p : pieces_of(value_from(ValueName{ V_PARTIAL, 0, 0, 0 }, { 3, 1, 1 }, 4), 2))
		b.n->message(++b.t, std::move(p));
	b.io.give_sums(*b.n, ++b.t);
	const ValueName s{ V_SUM, 0, 0, 0 };
	CHECK(c.values.has(s) && c.values.has(a1) && c.computing.allreduces_done() == 1);
	b.io.out.clear();
	b.t += S;
	b.n->message(b.t, pull_from({ these }, 0, 0));
	CHECK(b.io.out.size() == 1 && name_of(b.io.out[0].second.h) == a1 && b.io.out[0].second.h.part == (2u << 16 | 1));
	b.io.out.clear();
	b.n->message(++b.t, pull_from({ want(a1, WANT_ALL) }, 1, 0));
	CHECK(!b.io.out.empty() && name_of(b.io.out[0].second.h) == s);
}

// A node asked about a value it makes and has not made yet, on its way to it (its state usable, at the step before),
// tells the asker when it has made it (promise): the value when asked for it (WANT_ASK) and it fits a datagram (how 0),
// else that it has it (how 1: asked only to say; how 3: larger than a datagram); nothing when its push went to the asker
// (how 2: node 5 the pusher, node 1 not usable; the push its one datagram, once). Node 5 (shard 1) computes step 0;
// node 4 asks about shard 1's partial sum of all-reduce 0. A question about a value of a step beyond the next is no
// promise.
void test_promise()
{
	for (int how : { 0, 1, 2, 3 }) {
		TestBed b(5);
		if (how == 2)
			b.told(1, 1, false);
		const NodeRequest &c = b.c();
		Node &n = *b.n;
		const ValueName a{ V_PARTIAL, 0, 1, 0 }, far{ V_PARTIAL, 0, 1, 1 };
		n.message(++b.t, pull_from({ want(a, how == 1 ? WANT_SAY : WANT_ASK), want(far, WANT_ASK) }, 4, 0));
		CHECK(c.values.promised(a) && c.values.promised(a)->count(4) && !c.values.promised(far));
		CHECK(pushes_by_record(n, c) == (how == 2));
		b.io.out.clear();
		n.partial_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, how == 3 ? std::vector<char>{ 4, 1, 1 } : std::vector<char>{ 4, 1 });
		int values = 0;
		for (const auto &[x, m] : b.io.out)
			values += x == 4 && m.h.type == K_VALUE && name_of(m.h) == a;
		for (const Msg &m : b.io.mc)
			values += m.h.type == K_VALUE && name_of(m.h) == a;
		const std::vector<ValueName> said = said_to(b.io, 4);
		const bool have = std::count(said.begin(), said.end(), ValueName{ (uint8_t)(V_PARTIAL | NAME_HAVE), 0, 1, 0 }) == 1;
		CHECK(!c.values.promised(a) && n.counts().promises_kept == (how == 2 ? 0u : 1u));
		CHECK(values == (how == 0 || how == 2 ? 1 : 0) && have == (how == 1 || how == 3));
	}
}

void test_answer_one_relay()
{
	// the one order (protocol/order.h): those there first, then by evidence, then near, then not busy, then round
	// from where the asker starts for the thing
	std::vector<int> v = ask_order({ 9, 3, 5, 7, 11, 13 }, 16, 0, [](int x) { return x != 3; }, [](int x) { return x == 7 ? 2 : x == 5 ? 1 : 0; },
				       [](int x) { return x == 13; }, [](int x) { return x == 11; });
	CHECK(v == (std::vector<int>{ 7, 5, 13, 9, 11, 3 }));
	auto plain = [](std::vector<int> v, uint64_t start) {
		return ask_order(std::move(v), 10, start, [](int) { return true; }, [](int) { return 0; }, [](int) { return false; },
				 [](int) { return false; });
	};
	CHECK(plain({ 1, 4, 6, 9 }, 5) == (std::vector<int>{ 6, 9, 1, 4 }) && plain({ 1, 4, 6, 9 }, 15) == plain({ 1, 4, 6, 9 }, 5));
	{	// a thing's start is fixed by the asker and the thing; askers start apart
		std::set<int> firsts;
		for (int asker = 0; asker < 16; asker++) {
			CHECK(order_start(asker, 77) == order_start(asker, 77));
			firsts.insert(plain({ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }, order_start(asker, 77)).front());
		}
		CHECK(firsts.size() >= 5);
	}
	for (bool passed : { true, false }) {
		TestBed b(5);
		b.set.direct_both_ways = true;	// off in the tests' layouts (protocol/test_harness.h)
		const NodeRequest &c = b.c();
		b.n->partial_out(++b.t, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 4, 1, 1 });
		const ValueName a1{ V_PARTIAL, 0, 1, 0 };
		b.n->message(++b.t, pull_from({ want(a1, WANT_ASK) }, 4, 0));	// node 5 sends to node 4: not heard back
		b.t += 3 * S;
		for (int x : { 0, 1 })
			b.told(x, x, true);
		if (passed) {	// node 1 passes on to node 5 a record of node 4's
			NodeRecord r;
			r.shard = 0;
			r.ready = true;
			r.version = 1u << 20;
			r.counter = ++b.counter;
			Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
			w.h.src = 1;
			w.h.pos = 5;
			w.data = pack_inner(record_msg(r, 4));
			b.n->message(++b.t, std::move(w));
		}
		b.io.out.clear();
		b.io.reliably = 0;
		b.n->message(++b.t, pull_from({ want(a1, WANT_ALL) }, 4, 0));
		// in pieces, straight and through one node, each piece passed on as a datagram
		std::set<int> through;
		int straight = 0, relayed = 0;
		for (const auto &[x, m] : b.io.out) {
			Msg inner;
			if (m.h.type == K_RELAY && m.h.pos == 4 && relay_unwrap(m, inner) && inner.h.type == K_VALUE && inner.h.part &&
			    inner.h.src == 5) {
				through.insert(x);
				relayed++;
			}
			straight += x == 4 && m.h.type == K_VALUE && m.h.part;
		}
		CHECK(through.size() == 1 && (!passed || *through.begin() == 1) && straight >= 2 && relayed == straight && b.io.reliably == 0);
	}
	{	// a pull passed on by node 1: answered back through it, in pieces, nothing straight
		TestBed b(5);
		const NodeRequest &c = b.c();
		b.n->partial_out(++b.t, b.n->membership().load_epoch(), 1, c.state.version(), 0, 0, { 4, 1, 1 });
		const ValueName a1{ V_PARTIAL, 0, 1, 0 };
		b.io.out.clear();
		b.io.reliably = 0;
		Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
		w.h.src = 1;
		w.h.pos = 5;
		w.data = pack_inner(pull_from({ want(a1, WANT_ALL) }, 4, 0));
		b.n->message(++b.t, std::move(w));
		int back = 0, other = 0;
		for (const auto &[x, m] : b.io.out) {
			Msg inner;
			if (x == 1 && m.h.type == K_RELAY && m.h.pos == 4 && relay_unwrap(m, inner) && inner.h.type == K_VALUE && inner.h.part)
				back++;
			else if (m.h.type == K_VALUE || m.h.type == K_RELAY)
				other++;
		}
		CHECK(back >= 2 && other == 0 && b.io.reliably == 0);
	}
}

// On its way for the whole state on the giving side: behind everything else on its giver's link, its asker told at once
// that it is on its way and until when; unasked, its first pieces only (a millisecond of the link), the rest asked by
// piece at its taker's pace and sent from its bytes, whatever is on its way still; once those are gone, it is not
// here. Node 4 on shard 0.
void test_state_paced()
{
	Layout lay = ring_layout(2, 2, 12, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 12));
	NodeRequest &c = ProtocolTest::requests(n).at(1);
	CHECK(c.state.held() && usable(n, c) && c.computing.on());
	ProtocolTest::on(c.computing) = false;	// between steps (how it got there is not what this test is about)
	uint64_t t = 3 * S;
	auto ask = [&](uint64_t at, int x, int32_t has) {
		Msg rq = make_msg((uint16_t)K_STATE_REQ, 1, (uint32_t)has, 0, 0);
		rq.h.attempt = make_attempt(1, -1);
		rq.h.src = x;
		rq.h.from = 0;
		n.message(at, std::move(rq));
	};
	// its link up busy for 200 ms more, as it reckons (what it sent before)
	ProtocolTest::transport(n).up.set_free_at(t + 200 * MS);
	ProtocolTest::done(c.state) = 2;
	ask(t, 8, NO_STATE);
	CHECK(io.snapshots == 1);
	io.out.clear();
	const std::vector<char> blob(30 * default_link.datagram_max, 5);
	n.snapshot_ready(t + MS, n.membership().load_epoch(), 1, c.state.version(), c.state.n_past(), std::vector<char>(blob));
	const ValueName z{ V_STATE, 0, 0, 2 };
	const BulkId g{ 1, z, 8 };
	const int b = n.link.burst_pieces(), total = (int)pieces_in(n.transport().up.bytes(1, z)->size(), default_link.datagram_max);
	// nothing of it yet: word to node 8 that it is on its way, until its first pieces have left the link (as many as
	// a millisecond of it takes: node 8 asks the rest at its own pace)
	int pieces = 0, word = 0;
	for (const auto &[x, m] : io.out) {
		pieces += m.h.type == K_STATE && !m.data.empty();
		word += x == 8 && m.h.type == K_STATE && m.data.empty() && name_of(m.h) == z &&
			(uint64_t)(m.h.aux - 1) * MS + MS > n.serving().given_until(g) - (t + MS) && n.serving().given_until(g) > t + 200 * MS;
	}
	CHECK(pieces == 0 && word == 1 && b > 1 && total > b && n.transport().up.queued().size() == (size_t)b && n.serving().given_coming(g) && !io.wakes.empty());
	// asked again meanwhile: not snapped again, said to be on its way
	io.out.clear();
	ask(t + 2 * MS, 8, NO_STATE);
	CHECK(io.snapshots == 1 && io.out.size() == 1 && io.out[0].second.data.empty());
	// the link free: its first pieces go, in order
	io.out.clear();
	for (int i = 0; i < b && !n.transport().up.queued().empty(); i++)
		n.woken(std::max(io.wakes.back(), t + 200 * MS));
	auto sent = [&] {
		std::vector<int> idx;
		for (const auto &[x, m] : io.out)
			if (x == 8 && m.h.type == K_STATE && !m.data.empty() && (int)(m.h.part >> 16) == total)
				idx.push_back((int)(m.h.part & 0xffff));
		return idx;
	};
	std::vector<int> first;
	for (int i = 0; i < b; i++)
		first.push_back(i);
	CHECK(sent() == first && n.transport().up.queued().empty());
	// the rest at node 8's pace: pieces pulled by piece go, from its bytes, behind what is on its way, whatever is
	// (a window, and one of those before lost), nothing said
	auto pull = [&](uint64_t at, const std::vector<int> &want) {
		PullItem wnt;
		wnt.name = z;
		wnt.how = WANT_THESE;
		wnt.count = (uint16_t)total;
		wnt.first = (uint16_t)want.front();
		wnt.pieces.assign((size_t)(want.back() - want.front()) / 8 + 1, 0);
		for (int i : want)
			wnt.pieces[(size_t)(i - want.front()) / 8] |= (uint8_t)(1u << ((i - want.front()) % 8));
		Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 8;
		m.data = pull_data({ wnt });
		n.message(at, std::move(m));
	};
	auto said = [&](uint8_t bits) {
		int k = 0;
		for (const auto &[x, m] : io.out) {
			NodeRecord r;
			std::vector<ValueName> v;
			k += x == 8 && m.h.type == K_RECORD && why_of(m) == REC_NO && read_record(m, r, v) && v.size() == 1 &&
			     v[0] == (ValueName{ (uint8_t)(V_STATE | bits), 0, 0, 2 });
		}
		return k;
	};
	const uint64_t left = n.transport().up.going_of(g)->until;
	io.out.clear();
	const std::vector<int> window{ 2, b, b + 1, b + 2 };
	pull(left - 1, window);
	CHECK(said(NAME_COMING) == 0 && said(0) == 0 && n.transport().up.queued().size() == window.size() && sent().empty());
	for (int i = 0; i < 4 && !n.transport().up.queued().empty(); i++)
		n.woken(io.wakes.back());
	CHECK(sent() == window && n.transport().up.queued().empty());
	// its bytes go ask_after_ms after it has left: pulled then, it is not here
	const uint64_t gone = n.transport().up.going_of(g)->until + ms_ns(set.ask_after_ms) + 1;
	n.tick(gone);
	io.out.clear();
	pull(gone, { 1 });
	CHECK(said(0) == 1 && !n.transport().up.bytes(1, z));
	CHECK(!io.logged("WRONG"));
}
