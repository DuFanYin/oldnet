// Tests of answering a pull, and giving a KV cache (protocol/node/delivery/pull_serving.h).
#include <cstring>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace protocol;

// The node pulled from: a value larger than a datagram asked about is said to be here, not given; one wanted all,
// or by piece, is given, the pieces wanted alone; one in flight (not yet off this node's link up) is said to be
// coming, not sent again
TEST(give_by_piece)
{
	TestBed b(5);
	const NodeRequest &c = b.c();
	b.n->partial_out(++b.t, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 4, 1, 1 });	// node 5: shard 1's, not pushed
	const ValueName a1{ v_partial, 0, 1, 0 };
	b.io.out.clear();
	b.n->message(++b.t, pull_from({ want(a1, PullMode::ask) }, 4, 0));
	const ValueName have{ (uint8_t)(v_partial | name_have), 0, 1, 0 }, in_flight{ (uint8_t)(v_partial | name_in_flight), 0, 1, 0 };
	CHECK(b.io.out.size() == 1 && said_to(b.io, 4) == std::vector<ValueName>(1, have));
	b.io.out.clear();
	b.n->message(++b.t, pull_from({ want(a1, PullMode::all) }, 4, 0));
	CHECK(b.io.out.size() == 2 && b.io.out[0].first == 4 && b.io.out[0].second.h.part == (2u << 16) &&
	      b.io.out[1].second.data == std::vector<char>{ 1 } && b.n->counts().answered == 1 && b.n->counts().answered_bytes == 3);
	b.io.out.clear();
	b.n->message(++b.t, pull_from({ want(a1, PullMode::all) }, 4, 0));	// what it sent has not left its link yet
	CHECK(said_to(b.io, 4) == std::vector<ValueName>(1, in_flight));
	PullItem these = want(a1, PullMode::these);
	these.count = 2;
	these.pieces = { 2 };
	b.io.out.clear();
	b.t += S;
	b.n->message(b.t, pull_from({ these }, 0, 0));
	CHECK(b.io.out.size() == 1 && b.io.out[0].first == 0 && b.io.out[0].second.h.part == (2u << 16 | 1));
	CHECK(b.n->counts().repaired == 1 && b.n->counts().repaired_bytes == 1);
	// shard 0's partial sum in, the sum made: node 5's own partial sum is kept with it; the pieces of it wanted
	// are given as pieces of it, not the sum whole; wanted whole, the sum (it stands for both)
	for (Msg &p : datagrams(value_from(ValueName{ v_partial, 0, 0, 0 }, { 3, 1, 1 }, 4), 2))
		b.n->message(++b.t, std::move(p));
	b.io.give_sums(*b.n, ++b.t);
	const ValueName s{ v_sum, 0, 0, 0 };
	CHECK(c.values().has(s) && c.values().has(a1) && c.computing().has_sum(0) && !c.computing().has_sum(1));
	b.io.out.clear();
	b.t += S;
	b.n->message(b.t, pull_from({ these }, 0, 0));
	CHECK(b.io.out.size() == 1 && name_of(b.io.out[0].second.h) == a1 && b.io.out[0].second.h.part == (2u << 16 | 1));
	b.io.out.clear();
	b.n->message(++b.t, pull_from({ want(a1, PullMode::all) }, 1, 0));
	CHECK(!b.io.out.empty() && name_of(b.io.out[0].second.h) == s);
}

// A node asked about a value it makes and has not made yet, in flight to it (its KV cache able to progress, at the step before),
// tells the asker when it has made it (promise): the value when asked for it (PullMode::ask) and it fits a datagram (how 0),
// else that it has it (how 1: asked only to say; how 3: larger than a datagram); nothing when its push went to the asker
// (how 2: node 5 and node 4 one group, nodes 1 and 0 unable to progress; the push its one datagram, twice: its copy
// too, at the end of its run, its shard having no other node in groups). Node 5 (shard 1) computes step 0;
// node 4 asks about shard 1's partial sum of all-reduce 0. A question about a value of a step beyond the next is no
// promise.
TEST(promise)
{
	for (int how : { 0, 1, 2, 3 }) {
		TestBed b(5);
		if (how == 2) {		// pushing by the groups, to the nodes of the stage ready in its directory: node 4 its group's
			b.told(1, 1, false);
			b.told(0, 0, false);
			b.told(4, 4 % b.layout.S, true);
		}
		const RequestDelivery &d = b.d();
		const NodeRequest &c = d.request;
		Node &n = *b.n;
		const ValueName a{ v_partial, 0, 1, 0 }, far{ v_partial, 0, 1, 1 };
		n.message(++b.t, pull_from({ want(a, how == 1 ? PullMode::say : PullMode::ask), want(far, PullMode::ask) }, 4, 0));
		CHECK(promised_to(d, a).count(4) && promised_to(d, far).empty());
		CHECK(pushes_by_record(n, d) == (how == 2));
		b.io.out.clear();
		n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, how == 3 ? std::vector<char>{ 4, 1, 1 } : std::vector<char>{ 4, 1 });
		int values = 0;
		for (const auto &[x, m] : b.io.out)
			values += x == 4 && m.h.type == MsgKind::value && name_of(m.h) == a;
		const std::vector<ValueName> said = said_to(b.io, 4);
		const bool have = std::count(said.begin(), said.end(), ValueName{ (uint8_t)(v_partial | name_have), 0, 1, 0 }) == 1;
		CHECK(promised_to(d, a).empty() && n.counts().promises_fulfilled == (how == 2 ? 0u : 1u));
		CHECK(values == (how == 0 ? 1 : how == 2 ? 2 : 0) && have == (how == 1 || how == 3));
	}
}

TEST(answer_one_relay)
{
	// the one order (protocol/order.h): those there first, then by evidence, then not busy, then round from where the
	// asker starts for the thing
	std::vector<int> v = ask_order({ 9, 3, 5, 7, 11, 13 }, 16, 0, [](int x) { return x != 3; }, [](int x) { return x == 7 ? 2 : x == 5 ? 1 : 0; },
				       [](int x) { return x == 11; });
	CHECK(v == (std::vector<int>{ 7, 5, 9, 13, 11, 3 }));
	auto plain = [](std::vector<int> v, uint64_t start) {
		return ask_order(std::move(v), 10, start, [](int) { return true; }, [](int) { return 0; }, [](int) { return false; });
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
		const NodeRequest &c = b.c();
		b.n->partial_out(++b.t, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 4, 1, 1 });
		const ValueName a1{ v_partial, 0, 1, 0 };
		auto pull_of_4 = [&](PullMode how) {	// node 4 does not hear node 5 (heard_flag off)
			Msg p = pull_from({ want(a1, how) }, 4, 0);
			set_heard(p.h, false);
			return p;
		};
		b.n->message(++b.t, pull_of_4(PullMode::ask));	// node 5 sends to node 4: not heard back
		b.t += 3 * S;
		for (int x : { 0, 1 })
			b.told(x, x, true);
		if (passed) {	// node 1 passes on to node 5 a record of node 4's
			NodeRecord r;
			r.shard = 0;
			r.ready = true;
			r.version = 1u << 20;
			r.counter = ++b.counter;
			Msg w = make_msg(MsgKind::relay, 0, 0, 0, 0);
			w.h.src = 1;
			w.h.pos = 5;
			w.data = pack_inner(record_msg(r, 4));
			b.n->message(++b.t, std::move(w));
		}
		b.io.out.clear();
		b.io.reliably = 0;
		b.n->message(++b.t, pull_of_4(PullMode::all));
		// in pieces, straight and through one node, each piece passed on as a datagram
		std::set<int> through;
		int straight = 0, relayed = 0;
		for (const auto &[x, m] : b.io.out) {
			Msg inner;
			if (m.h.type == MsgKind::relay && m.h.pos == 4 && relay_unwrap(m, inner) && inner.h.type == MsgKind::value && inner.h.part &&
			    inner.h.src == 5) {
				through.insert(x);
				relayed++;
			}
			straight += x == 4 && m.h.type == MsgKind::value && m.h.part;
		}
		CHECK(through.size() == 1 && (!passed || *through.begin() == 1) && straight >= 2 && relayed == straight && b.io.reliably == 0);
	}
	{	// a pull passed on by node 1: answered back through it, in pieces, nothing straight
		TestBed b(5);
		const NodeRequest &c = b.c();
		b.n->partial_out(++b.t, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 4, 1, 1 });
		const ValueName a1{ v_partial, 0, 1, 0 };
		b.io.out.clear();
		b.io.reliably = 0;
		Msg w = make_msg(MsgKind::relay, 0, 0, 0, 0);
		w.h.src = 1;
		w.h.pos = 5;
		w.data = pack_inner(pull_from({ want(a1, PullMode::all) }, 4, 0));
		b.n->message(++b.t, std::move(w));
		int back = 0, other = 0;
		for (const auto &[x, m] : b.io.out) {
			Msg inner;
			if (x == 1 && m.h.type == MsgKind::relay && m.h.pos == 4 && relay_unwrap(m, inner) && inner.h.type == MsgKind::value && inner.h.part)
				back++;
			else if (m.h.type == MsgKind::value || m.h.type == MsgKind::relay)
				other++;
		}
		CHECK(back >= 2 && other == 0 && b.io.reliably == 0);
	}
}

// In flight for the KV cache on the giving side: behind everything else on its giver's link, its asker told at once
// that it is in flight and until when; unasked, its first pieces only (a millisecond of the link), the rest asked by
// piece at its taker's pace and sent from its bytes, whatever is in flight still; once those are gone, it is not
// here. Node 4 on shard 0.
TEST(kv_cache_paced)
{
	Layout layout = ring_layout(2, 2, 12, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(layout, default_link, set, 4, io, io, io, io);
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 12));
	const NodeRequest &c = n.requests().at(1).request;
	CHECK(c.kv_cache().held() && can_progress(n, c) && c.computing().on());
	uint64_t t = 3 * S;
	// its link up busy for 200 ms more, as it reckons: what it sent before, its partial sum of step 0 (500 KB at 20
	// Mbit/s) to its stage, to node 5 of shard 1, the one node ready there it has heard of
	NodeRecord r;
	r.shard = 1;
	r.ready = true;
	r.version = 1u << 20;
	r.counter = 1;
	r.requests.push_back(RequestStatus{ 1, make_attempt(1, -1), -1, true });
	n.message(t, record_msg(r, 5));
	n.partial_out(t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, std::vector<char>(500000, 1));
	// then between steps, after step 2 (how it got there is not what this test is about): node 0, of its shard, gives it
	// its KV cache
	n.message(t, kv_cache_from(0, 0, make_attempt(1, -1), 2, Snapshot{ 1, 7, 3, {} }));
	CHECK(c.kv_cache().done() == 2 && !c.computing().on());
	auto ask = [&](uint64_t at, int x, int32_t has) {
		Msg rq = make_msg(MsgKind::kv_cache_ask, 1, (uint32_t)has, 0, 0);
		rq.h.attempt = make_attempt(1, -1);
		rq.h.src = x;
		rq.h.from = 0;
		set_heard(rq.h, true);	// the asker hears this node
		n.message(at, std::move(rq));
	};
	ask(t, 8, no_step);
	CHECK(io.snapshots == 1);
	io.out.clear();
	io.wakes.clear();
	const std::vector<char> blob(30 * default_link.datagram_max, 5);
	n.snapshot_ready(t + ns_per_ms, n.assignment().load_epoch(), 1, c.kv_cache().version(), c.kv_cache().n_past(), std::vector<char>(blob));
	const ValueName z{ v_kv_cache, 0, 0, 2 };
	const int b = n.link.burst_pieces(),
		  total = (int)pieces_in(pack_snapshot(Snapshot{ c.shape().M(), c.shape().last(), c.kv_cache().n_past(), blob }).size(), default_link.datagram_max);
	// nothing of it yet: word to node 8 that it is in flight, until its first pieces have left the link (as many as
	// a millisecond of it takes: node 8 asks the rest at its own pace); they wait for the link, free when the node asked
	// to be woken
	CHECK(io.wakes.size() == 1);
	const uint64_t busy = io.wakes.back();
	CHECK(busy >= t + 200 * ns_per_ms);
	int pieces = 0, word = 0;
	for (const auto &[x, m] : io.out) {
		pieces += m.h.type == MsgKind::kv_cache && !m.data.empty();
		word += x == 8 && m.h.type == MsgKind::kv_cache && m.data.empty() && name_of(m.h) == z &&
			t + ns_per_ms + (uint64_t)m.h.aux * ns_per_ms > busy + (uint64_t)b * default_link.up_ns((size_t)default_link.datagram_max);
	}
	CHECK(pieces == 0 && word == 1 && b > 1 && total > b);
	// asked again meanwhile: not snapped again, said to be in flight
	io.out.clear();
	ask(t + 2 * ns_per_ms, 8, no_step);
	CHECK(io.snapshots == 1 && io.out.size() == 1 && io.out[0].second.data.empty());
	// the link free: its first pieces go, in order, and nothing more waits
	io.out.clear();
	CHECK(io.wakes.back() == busy);
	woken_while_asked(n, io);
	auto sent = [&] {
		std::vector<int> idx;
		for (const auto &[x, m] : io.out)
			if (x == 8 && m.h.type == MsgKind::kv_cache && !m.data.empty() && (int)(m.h.part >> 16) == total)
				idx.push_back((int)(m.h.part & 0xffff));
		return idx;
	};
	std::vector<int> first;
	for (int i = 0; i < b; i++)
		first.push_back(i);
	CHECK(sent() == first);
	// the rest at node 8's pace: pieces pulled by piece go, from its bytes, behind what is in flight, whatever is
	// (a window, and one of those before missing), nothing said
	auto pull = [&](uint64_t at, const std::vector<int> &want) {
		PullItem wnt;
		wnt.name = z;
		wnt.how = PullMode::these;
		wnt.count = (uint16_t)total;
		wnt.first = (uint16_t)want.front();
		wnt.pieces.assign((size_t)(want.back() - want.front()) / 8 + 1, 0);
		for (int i : want)
			wnt.pieces[(size_t)(i - want.front()) / 8] |= (uint8_t)(1u << ((i - want.front()) % 8));
		Msg m = make_msg(MsgKind::pull, 1, 0, 0, 0);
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
			k += x == 8 && m.h.type == MsgKind::record && why_of(m) == rec_no && read_record(m, r, v) && v.size() == 1 &&
			     v[0] == (ValueName{ (uint8_t)(v_kv_cache | bits), 0, 0, 2 });
		}
		return k;
	};
	const uint64_t piece = default_link.up_ns((size_t)default_link.datagram_max);	// a piece's time on the link
	const uint64_t left = busy + (uint64_t)b * piece;	// when its first pieces have left the link up
	io.out.clear();
	io.wakes.clear();
	const std::vector<int> window{ 0, b, b + 1, b + 2 };
	pull(left - 1, window);
	CHECK(said(name_in_flight) == 0 && said(0) == 0 && sent().empty() && io.wakes.size() == 1 && io.wakes.back() >= left);
	woken_while_asked(n, io);
	const uint64_t went = io.wakes.back();	// when they went, the link free
	CHECK(sent() == window);
	// its bytes go ask_after_ms after it has left: pulled then, it is not here
	const uint64_t gone = went + window.size() * piece + ms_ns(set.ask_after_ms) + 1;
	n.tick(gone);
	io.out.clear();
	pull(gone, { 1 });
	CHECK(said(0) == 1);
	CHECK(!io.logged("WRONG"));
}
