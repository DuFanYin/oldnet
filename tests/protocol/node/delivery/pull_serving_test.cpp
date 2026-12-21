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
	b.fresh();
	b.n->message(++b.t, pull_from({ want(a1, PullMode::ask) }, 4, 0));
	const ValueName have{ (uint8_t)(v_partial | name_have), 0, 1, 0 }, in_flight{ (uint8_t)(v_partial | name_in_flight), 0, 1, 0 };
	CHECK(b.io.sent().size() == 1 && said_to(b.io, 4) == std::vector<ValueName>(1, have));
	b.fresh();
	b.n->message(++b.t, pull_from({ want(a1, PullMode::all) }, 4, 0));
	CHECK(b.io.sent().size() == 2 && b.io.sent()[0].first == 4 && b.io.sent()[0].second.h.part == (2u << 16) &&
	      b.io.sent()[1].second.data == std::vector<char>{ 1 } && b.n->counts().answered == 1 && b.n->counts().answered_bytes == 3);
	b.fresh();
	b.n->message(++b.t, pull_from({ want(a1, PullMode::all) }, 4, 0));	// what it sent has not left its link yet
	CHECK(said_to(b.io, 4) == std::vector<ValueName>(1, in_flight));
	PullItem these = want(a1, PullMode::these);
	these.count = 2;
	these.pieces = { 2 };
	b.fresh();
	b.t += S;
	b.n->message(b.t, pull_from({ these }, 0, 0));
	CHECK(b.io.sent().size() == 1 && b.io.sent()[0].first == 0 && b.io.sent()[0].second.h.part == (2u << 16 | 1));
	CHECK(b.n->counts().repaired == 1 && b.n->counts().repaired_bytes == 1);
	// shard 0's partial sum in, the sum made: node 5's own partial sum is kept with it; the pieces of it wanted
	// are given as pieces of it, not the sum whole; wanted whole, the sum (it stands for both)
	for (Msg &p : datagrams(value_from(ValueName{ v_partial, 0, 0, 0 }, { 3, 1, 1 }, 4), 2))
		b.n->message(++b.t, std::move(p));
	b.io.give_sums(*b.n, ++b.t);
	const ValueName s{ v_sum, 0, 0, 0 };
	CHECK(c.values().has(s) && c.values().has(a1) && c.computing().has_sum(0) && !c.computing().has_sum(1));
	b.fresh();
	b.t += S;
	b.n->message(b.t, pull_from({ these }, 0, 0));
	CHECK(b.io.sent().size() == 1 && name_of(b.io.sent()[0].second.h) == a1 && b.io.sent()[0].second.h.part == (2u << 16 | 1));
	b.fresh();
	b.n->message(++b.t, pull_from({ want(a1, PullMode::all) }, 1, 0));
	CHECK(!b.io.sent().empty() && name_of(b.io.sent()[0].second.h) == s);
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
		TestNode &n = *b.n;
		const ValueName a{ v_partial, 0, 1, 0 }, far{ v_partial, 0, 1, 1 };
		n.message(++b.t, pull_from({ want(a, how == 1 ? PullMode::say : PullMode::ask), want(far, PullMode::ask) }, 4, 0));
		CHECK(promised_to(d, a).count(4) && promised_to(d, far).empty());
		CHECK(pushes_by_record(n, d) == (how == 2));
		b.fresh();
		n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, how == 3 ? std::vector<char>{ 4, 1, 1 } : std::vector<char>{ 4, 1 });
		int values = 0;
		for (const auto &[x, m] : b.io.sent())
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
		b.n->message(++b.t, pull_of_4(PullMode::ask));	// node 5 sends to node 4 (its answer): not heard back
		b.t += 2 * S;
		b.n->message(++b.t, pull_of_4(PullMode::ask));	// two periods on, again: not heard back, of what it should have
		b.t += S;					// heard (sent within two periods)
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
		b.fresh();
		b.n->message(++b.t, pull_of_4(PullMode::all));
		// in pieces, straight and through one node, each piece passed on as a datagram
		std::set<int> through;
		int straight = 0, relayed = 0;
		for (const auto &[x, m] : b.io.sent()) {
			Msg inner;
			if (m.h.type == MsgKind::relay && m.h.pos == 4 && relay_unwrap(m, inner) && inner.h.type == MsgKind::value && inner.h.part &&
			    inner.h.src == 5) {
				through.insert(x);
				relayed++;
			}
			straight += x == 4 && m.h.type == MsgKind::value && m.h.part;
		}
		CHECK(through.size() == 1 && (!passed || *through.begin() == 1) && straight >= 2 && relayed == straight);
	}
	{	// a pull passed on by node 1: answered back through it, in pieces, nothing straight
		TestBed b(5);
		const NodeRequest &c = b.c();
		b.n->partial_out(++b.t, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 4, 1, 1 });
		const ValueName a1{ v_partial, 0, 1, 0 };
		b.fresh();
		Msg w = make_msg(MsgKind::relay, 0, 0, 0, 0);
		w.h.src = 1;
		w.h.pos = 5;
		w.data = pack_inner(pull_from({ want(a1, PullMode::all) }, 4, 0));
		b.n->message(++b.t, std::move(w));
		int back = 0, other = 0;
		for (const auto &[x, m] : b.io.sent()) {
			Msg inner;
			if (x == 1 && m.h.type == MsgKind::relay && m.h.pos == 4 && relay_unwrap(m, inner) && inner.h.type == MsgKind::value && inner.h.part)
				back++;
			else if (m.h.type == MsgKind::value || m.h.type == MsgKind::relay)
				other++;
		}
		CHECK(back >= 2 && other == 0);
	}
}

// In flight for the KV cache on the giving side: behind everything else on its giver's link, its asker told that it is
// in flight and until when (in turn with what else the giver sends, ahead of the pieces); unasked, its first pieces only
// (a millisecond of the link), the rest asked by piece at its taker's pace and sent from its bytes, whatever is in
// flight still; once those are gone, it is not here. Node 4 on shard 0.
TEST(kv_cache_paced)
{
	Layout layout = ring_layout(2, 2, 12, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);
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
	io.forget_sent_so_far();	// on the way: the partial sum waits for the link
	const std::vector<char> blob(30 * default_link.piece_max(), 5);
	n.snapshot_ready(t + ns_per_ms, n.assignment().load_epoch(), 1, c.kv_cache().version(), c.kv_cache().n_past(), std::vector<char>(blob));
	const ValueName z{ v_kv_cache, 0, 0, 2 };
	const int b = n.link.burst_pieces(),
		  total = (int)pieces_in(pack_snapshot(Snapshot{ c.shape().M(), c.shape().last(), c.kv_cache().n_past(), blob }).size(), default_link.piece_max());
	auto ours = [&](const std::pair<int, Msg> &x) { return x.first == 8 && x.second.h.type == MsgKind::kv_cache; };
	// nothing of it yet: it waits behind the partial sum, 200 ms of the link as the node reckons
	CHECK(n.uplink.free_at(t + ns_per_ms) >= t + 200 * ns_per_ms && std::none_of(io.sent_so_far().begin(), io.sent_so_far().end(), ours) && b > 1 &&
	      total > b);
	// asked again meanwhile: not snapped again
	ask(t + 2 * ns_per_ms, 8, no_step);
	CHECK(io.snapshots == 1);
	// Then, in turn with the rest (behind the partial sum): word to node 8 that it is in flight, to each ask, until its
	// first pieces have left the link (as many as a millisecond of it takes: node 8 asks the rest at its own pace); then
	// they, in order; nothing more
	io.settle();
	auto sent = [&] {
		std::vector<int> idx;
		for (const auto &[x, m] : io.sent_so_far())
			if (x == 8 && m.h.type == MsgKind::kv_cache && !m.data.empty() && (int)(m.h.part >> 16) == total)
				idx.push_back((int)(m.h.part & 0xffff));
		return idx;
	};
	std::vector<int> first;
	for (int i = 0; i < b; i++)
		first.push_back(i);
	CHECK(sent() == first);
	std::vector<int32_t> words;	// the words' times in flight
	uint64_t left = 0, first_left = 0;	// when its first pieces had left the link, the first of them
	for (size_t i = 0; i < io.sent_so_far().size(); i++) {
		const auto &[x, m] = io.sent_so_far()[i];
		if (!ours(io.sent_so_far()[i]))
			continue;
		if (m.data.empty()) {
			CHECK(name_of(m.h) == z && left == 0);	// ahead of the pieces
			words.push_back(m.h.aux);
		} else {
			first_left = first_left ? first_left : io.left_at(i);
			left = io.left_at(i);
		}
	}
	CHECK(words.size() == 2 && t + ns_per_ms + (uint64_t)words[0] * ns_per_ms >= left && first_left >= t + 200 * ns_per_ms);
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
		for (const auto &[x, m] : io.sent()) {
			NodeRecord r;
			std::vector<ValueName> v;
			k += x == 8 && m.h.type == MsgKind::record && why_of(m) == rec_no && read_record(m, r, v) && v.size() == 1 &&
			     v[0] == (ValueName{ (uint8_t)(v_kv_cache | bits), 0, 0, 2 });
		}
		return k;
	};
	io.forget_sent();
	const std::vector<int> window{ 0, b, b + 1, b + 2 };
	pull(left - 1, window);	// its first pieces not all off the link yet
	io.settle();
	CHECK(said(name_in_flight) == 0 && said(0) == 0 && sent() == window && io.left_at(0) > left);
	const uint64_t went = io.link_free();	// when they had left the link
	// its bytes go ask_after_ms after it has left: pulled then, it is not here
	const uint64_t gone = went + ms_ns(set.ask_after_ms) + 1;
	n.tick(gone);
	io.settle();
	io.forget_sent();
	pull(io.now, { 1 });
	io.settle();
	CHECK(said(0) == 1);
	CHECK(!io.logged("WRONG"));
}
