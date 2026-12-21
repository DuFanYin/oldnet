// Tests of who pushes what a shard makes, to whom (protocol/node/pushing/pushing_nodes.h).
#include <cstring>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace protocol;

// The tensor-parallel groups, on 2 stages of 4 shards, 16 nodes: node q and node q + 8 on shard q (stage 0: shards
// 0 to 3; stage 1: shards 4 to 7), seen from node 1 (TestBed(1, 4)); every node told able to progress but those in
// `out` (told unable: failed, as the others' records show it)
static void tell_all(TestBed &b, const std::set<int> &out = {})
{
	for (int x = 0; x < 16; x++)
		if (x != 1)
			b.told(x, x % 8, !out.count(x));
}

// Complete: two groups, nodes 0 to 3 and nodes 8 to 11 on stage 0 (4 to 7, 12 to 15 on stage 1). Within a group, a
// partial sum to its group's node of each other rank, in pieces from one node; a token, of one datagram, from the last
// stage's shard of the rank, its group's node and the next group's; what a stage hands on to the next stage's shard of
// the rank, the i-th node from the i-th. No hot standbys: nobody is handed a sum whole. Every node pushes its shard's
// values
TEST(groups_complete)
{
	TestBed b(1, 4);
	tell_all(b);
	TensorParallelGroups g = groups_of(*b.n, b.d());
	for (int q = 0; q < 8; q++)
		CHECK(g.pool(q) == (std::vector<int>{ q, q + 8 }));
	CHECK(g.pool(-1).empty() && g.pool(8).empty());	// no shard (a node off its shard asks of -1)
	const ValueName a0{ v_partial, 0, 0, 0 }, a1{ v_partial, 0, 1, 0 }, sum{ v_sum, 0, 0, 0 }, tok{ v_token, 0, 0, 0 }, hid{ v_hidden, 0, 0, 0 };
	CHECK(g.sources(a0, 1) == std::vector<int>{ 0 } && g.sources(a0, 9) == std::vector<int>{ 8 } && g.sources(a1, 9).empty());
	CHECK(g.sources(tok, 2) == (std::vector<int>{ 6, 14 }) && g.sources(tok, 10) == (std::vector<int>{ 14, 6 }) && g.sources(tok, 6).empty());
	CHECK(g.sources(hid, 4) == std::vector<int>{ 0 } && g.sources(hid, 12) == std::vector<int>{ 8 } && g.sources(hid, 13) == std::vector<int>{ 9 } &&
	      g.sources(hid, 0).empty());
	CHECK(g.sources(sum, 9).empty() && g.sources(sum, 1).empty());
	for (int x = 0; x < 16; x++)
		CHECK(g.busy(x));
}

// A quarter killed (nodes 8, 2, 13 and 7): stage 0's shards 0 and 2 have one candidate each, stage 1's 5 and 7: one
// group a stage, of the candidates first by number on each rank; nodes 9 and 11, 12 and 14 hot standbys. A standby is
// handed each sum whole by its shard's node in the group, pushes nothing and is pushed no partial sum; a value of one
// datagram comes twice from the one node of the giving shard in a group (its copy at the end of that node's run); a shard's nodes but the first take what is
// handed to their shard from it too
TEST(groups_quarter_killed)
{
	TestBed b(1, 4);
	tell_all(b, { 8, 2, 13, 7 });
	TensorParallelGroups g = groups_of(*b.n, b.d());
	CHECK(g.pool(0) == std::vector<int>{ 0 } && g.pool(1) == std::vector<int>{ 1 } && g.pool(2) == std::vector<int>{ 10 } &&
	      g.pool(3) == std::vector<int>{ 3 } && g.pool(5) == std::vector<int>{ 5 } && g.pool(6) == std::vector<int>{ 6 });
	const ValueName a1{ v_partial, 0, 1, 0 }, a2{ v_partial, 0, 2, 0 }, sum{ v_sum, 0, 0, 0 }, tok{ v_token, 0, 0, 0 };
	CHECK(g.sources(a1, 10) == std::vector<int>{ 1 } && g.sources(a2, 3) == std::vector<int>{ 10 } && g.sources(a1, 11).empty() &&
	      g.sources(a1, 2).empty());
	CHECK(g.sources(sum, 9) == std::vector<int>{ 1 } && g.sources(sum, 11) == std::vector<int>{ 3 } && g.sources(sum, 1).empty() &&
	      g.sources(sum, 2) == std::vector<int>{ 10 });
	CHECK(g.sources(tok, 10) == (std::vector<int>{ 6, 6 }) && g.sources(tok, 2) == (std::vector<int>{ 6, 6 }));
	CHECK(g.busy(1) && g.busy(10) && !g.busy(9) && !g.busy(2) && !g.busy(12));
}

// Half killed (nodes 0, 9, 2, 3 on stage 0; 4, 13, 6, 15 on stage 1): one node of each shard left, no two of them of the
// same number's column; the groups are formed of them all the same, a node of each rank: nodes 8, 1, 10 and 11, nodes
// 12, 5, 14 and 7, each node's partial sum to the other three
TEST(groups_half_killed)
{
	TestBed b(1, 4);
	tell_all(b, { 0, 9, 2, 3, 4, 13, 6, 15 });
	TensorParallelGroups g = groups_of(*b.n, b.d());
	const std::vector<int> stage0{ 8, 1, 10, 11 };
	for (int r = 0; r < 4; r++) {
		CHECK(g.pool(r) == std::vector<int>{ stage0[r] });
		for (int k = 0; k < 4; k++)
			CHECK(k == r || g.sources(ValueName{ v_partial, 0, r, 0 }, stage0[k]) == std::vector<int>{ stage0[r] });
	}
	CHECK(g.pool(4) == std::vector<int>{ 12 } && g.pool(7) == std::vector<int>{ 7 });
	CHECK(g.sources(ValueName{ v_hidden, 0, 0, 0 }, 12) == std::vector<int>{ 8 } && g.sources(ValueName{ v_hidden, 0, 0, 0 }, 4) == std::vector<int>{ 8 });
}

// Each node forms the groups of its own records: while two differ, they differ. Node 1 has heard node 0 is unable to
// progress, node 2 not yet: for node 1 one group on stage 0, node 10 a hot standby that nobody pushes partial sums to;
// for node 2 two, node 9 pushing shard 1's partial sum to node 10. What one of them waits for from a node that does not
// send it to it is pulled. Once node 2 hears it too, they agree
TEST(groups_moment_disagree)
{
	TestBed one(1, 4), two(2, 4);
	tell_all(one, { 0 });
	for (int x = 0; x < 16; x++)
		if (x != 2)
			two.told(x, x % 8, true);
	const ValueName a1{ v_partial, 0, 1, 0 };
	CHECK(groups_of(*one.n, one.d()).sources(a1, 10).empty() && groups_of(*two.n, two.d()).sources(a1, 10) == std::vector<int>{ 9 });
	CHECK(groups_of(*one.n, one.d()).sources(a1, 2) == std::vector<int>{ 1 } && groups_of(*two.n, two.d()).sources(a1, 2) == std::vector<int>{ 1 });
	two.told(0, 0, false);
	CHECK(groups_of(*two.n, two.d()).sources(a1, 10).empty() && groups_of(*two.n, two.d()).pool(0) == groups_of(*one.n, one.d()).pool(0));
}

// The order of a shard's nodes, by the evidence: the candidates not behind, then those behind, then the rest. Behind:
// one catching up, or one that told it is later than the least late of those not catching up by more than
// missing_timeout_ms; this node judges itself by what it told, as the others do
TEST(order_by_lateness)
{
	TestBed b(4, 2, { 70, 71, 72, 73, 74 });	// nodes 0, 1 and 5 told it can progress; the tokens of steps 0 .. 4 had
	const RequestDelivery &d = b.d();
	const NodeRequest &c = d.request;
	TestNode &n = *b.n;
	auto order = [&](int q) { return groups_of(n, d).pool(q); };
	CHECK(order(0) == (std::vector<int>{ 0, 4 }) && order(1) == (std::vector<int>{ 1, 5 }));
	b.told(1, 1, true, 1, false, 300);	// node 1 told it is 300 ms late: after node 5
	CHECK(order(1) == (std::vector<int>{ 5, 1 }));
	b.told(5, 1, true, 1, false, 290);	// node 5 as late but 10 ms, within the missing timeout
	CHECK(order(1) == (std::vector<int>{ 1, 5 }));
	b.told(5, 1, true, 1, false, 279);	// 21 ms: node 1 behind again
	CHECK(order(1) == (std::vector<int>{ 5, 1 }));
	b.told(1, 1, true, 1, true);	// node 1 catching up: behind
	CHECK(order(1) == (std::vector<int>{ 5, 1 }));
	b.told(1, 1, true, 1);	// node 1 caught up, not late: node 5 behind it
	CHECK(order(1) == (std::vector<int>{ 1, 5 }));
	// of this node's shard: its compute side took 300 ms longer on step 1 than node 0's; this node counts by what it
	// told, from its poll period on, as node 0 and the takers do
	b.step_to(1, ms_ns(400));
	b.told(0, 0, true, 1, false, 0, 100);
	CHECK(lateness(n, c) == 300 && n.pushing().records_for_pushing(c.id()).own == 0 && order(0) == (std::vector<int>{ 0, 4 }));
	n.tick(b.t += ms_ns(b.set.poll_ms));
	CHECK(n.pushing().records_for_pushing(c.id()).own == 300 && order(0) == (std::vector<int>{ 0, 4 }));
	b.told(0, 0, true, 1, false, 500);	// node 0 later still: this node first
	CHECK(order(0) == (std::vector<int>{ 4, 0 }));
	b.told(0, 0, false);	// node 0's KV cache unable to progress: not a candidate
	CHECK(order(0) == (std::vector<int>{ 4 }));
}

// How late a node is (lateness): how much longer than another node of its shard its compute side took on the step that
// node last told it did (its record says how long), the most of the shard's nodes whose records are renewed and say able
// to progress; a step it has not done yet, by its last if the two are alike (both a prompt's chunks, or both decode
// steps); a step it did a step or more before (not among those whose times it keeps), not at all. Measured when it tells
// its neighbours and told from then on, its records saying how long its compute side took on its last step. Not when it
// did the step: a node later down its group's chain does its steps later, and is no slower
TEST(lateness_by_compute_times)
{
	TestBed b(4, 2, { 70, 71, 72, 73, 74, 75 });	// node 0 the other node of this node's shard; step 0 the prompt's chunk
	const RequestDelivery &d = b.d();
	const NodeRequest &c = d.request;
	TestNode &n = *b.n;
	CHECK(lateness(n, c) == 0);
	b.step_to(0, ms_ns(400));	// the prompt's chunk
	b.told(0, 0, true, 1, false, 0, 100);	// node 0 has done step 1, a decode step: not alike
	CHECK(lateness(n, c) == 0);
	b.step_to(1, ms_ns(400));
	CHECK(c.kv_cache().took(1).value_or(0) / 1000000 == 400 && lateness(n, c) == 300);	// 400 ms on step 1, node 0 100
	b.told(0, 0, false, 1, false, 0, 100);	// unable to progress: not counted
	CHECK(lateness(n, c) == 0);
	b.told(0, 0, true, 3, false, 0, 50);	// node 0 has done step 3, this node not yet: by its step 1, alike
	CHECK(lateness(n, c) == 350);
	b.step_to(3, ms_ns(70));	// steps 2 and 3, 70 ms each
	CHECK(c.kv_cache().took(3) == ms_ns(70) && lateness(n, c) == 20);
	b.told(0, 0, true, 3, false, 0, 80);	// node 0 took longer on it: not late
	CHECK(lateness(n, c) == 0);
	b.step_to(5);
	b.told(0, 0, true, 1, false, 0, 0);	// step 1, four before this node's: its time not kept, not late
	CHECK(!c.kv_cache().took(1) && lateness(n, c) == 0);
	b.told(0, 0, true, 3, false, 0, 30);	// step 3, 40 ms less than this node's
	CHECK(lateness(n, c) == 40 && n.pushing().records_for_pushing(c.id()).own == 0);
	b.fresh();
	n.tick(b.t + ms_ns(b.set.poll_ms));	// told at its poll period
	const std::vector<RequestStatus> s = told_status(b.io, 0);
	CHECK(n.pushing().records_for_pushing(c.id()).own == 40 && s.size() == 1 && s[0].for_pushing == 40 && s[0].done == 5 &&
	      c.kv_cache().took(5) && s[0].took_ms == (int32_t)(*c.kv_cache().took(5) / 1000000));
}

// The order of a shard's nodes by the evidence of who is catching up: a node catching up (it took a KV cache) is
// behind: of itself at once, of another by its KV cache request and what its record says for pushing
// (catching_said), until a record of it taken later says otherwise. An input pulled whole neither begins catching up
// nor ends it. One that begins to catch up tells its record at once; one that caught up counts itself behind until its
// next record has said so. A node whose record is not renewed is no candidate. At an attempt's start a node ready on
// the shard counts before its record of the attempt has come, for two poll periods.
TEST(order_by_evidence)
{
	auto told_catching = [](TestBed &b, int x) {	// the records this node told node x, gone: catching up or not
		b.settle();
		std::vector<bool> out;
		for (const RequestStatus &s : told_status(b.io, x))
			out.push_back(s.for_pushing == catching_said);
		return out;
	};
	// ... some, every one saying the same (its records over a while: it tells one each poll period, woken for it)
	auto all_say = [](const std::vector<bool> &told, bool catching) {
		return !told.empty() && std::ranges::all_of(told, [&](bool x) { return x == catching; });
	};
	using V = std::vector<int>;
	{	// node 0, the lowest-numbered of shard 0, and node 4 (this node)
		TestBed b;
		const RequestDelivery &d = b.d();
		const NodeRequest &c = d.request;
		TestNode &n = *b.n;
		auto order = [&] { return groups_of(n, d).pool(0); };
		CHECK(order() == V({ 0, 4 }));
		Msg q = make_msg(MsgKind::kv_cache_ask, 1, (uint32_t)no_step, 0, 0);	// node 0 asks its shard for a KV cache
		q.h.src = 0;
		q.h.from = 0;
		q.h.attempt = make_attempt(1, -1);
		n.message(++b.t, std::move(q));
		CHECK(catching_up(n, d, 0) && order() == V({ 4, 0 }));
		b.told(0, 0, true, -1, true);	// its record says so
		CHECK(catching_up(n, d, 0) && order() == V({ 4, 0 }));
		b.told(0, 0, true);		// caught up
		CHECK(!catching_up(n, d, 0) && order() == V({ 0, 4 }));
		b.fresh();
		// this node takes node 0's KV cache: its record told at once; behind node 0
		n.message(++b.t, kv_cache_from(0, 0, make_attempt(1, -1), 0, Snapshot{ 1, 7, 1, {} }));
		CHECK(c.kv_cache().done() == 0 && n.counts().catch_ups == 1);
		CHECK(told_catching(b, 0) == std::vector<bool>{ true });
		CHECK(order() == V({ 0, 4 }) && catching_up(n, d, 4));
		b.fresh();
		n.message(++b.t, kv_cache_from(0, 0, make_attempt(1, -1), 1, Snapshot{ 1, 7, 2, {} }));	// catching up already: nothing told again
		CHECK(c.kv_cache().done() == 1 && n.counts().catch_ups == 1 && told_catching(b, 0).empty());
		b.told(0, 0, true, 1, true);	// both catching up, at one step: both behind, by number
		CHECK(order() == V({ 0, 4 }) && catching_up(n, d, 0));
	}
	{	// node 0's record not renewed for two and a half poll periods (it missed its periodic record twice: killed, cut,
		// stopped): no longer a candidate, for this node and for those that ask who pushes alike; renewed, it is again
		// (shard 1's records not renewed either: no complete group, a shard's candidates push)
		TestBed b;
		const RequestDelivery &d = b.d();
		TestNode &n = *b.n;
		auto order = [&] { return groups_of(n, d).pool(0); };
		b.told(0, 0, true);
		const uint64_t t0 = b.t, p = ms_ns(b.set.poll_ms);
		n.tick(t0 + 5 * p / 2);
		CHECK(order() == V({ 0, 4 }) && contacts_of(n).alive(0, n.clock().now()));
		n.tick(t0 + 5 * p / 2 + 1);
		CHECK(order() == V({ 4 }) && contacts_of(n).alive(0, n.clock().now()));
		b.t = t0 + 5 * p / 2 + 2;
		b.told(0, 0, true);
		CHECK(order() == V({ 0, 4 }));
	}
	{	// node 6 (shard 2, stage 1) pulls step 0's input whole from node 2, the other node of its shard: not catching
		// up by that (its push did not come, which a cut from the pushing node does to a node level with the others). Then
		// it takes a KV cache: catching up; step 1's input pulled whole does not end it; step 2's input pushed does,
		// and it counts itself behind until its next record says so
		TestBed b(6);
		const RequestDelivery &d = b.d();
		const NodeRequest &c = d.request;
		TestNode &n = *b.n;
		b.told(2, 2, true);
		auto hidden = [&](int32_t step, int32_t pos, int src) {
			std::vector<char> d(14, 1);
			const int32_t shape[2] = { c.shape().M(), c.shape().last() };
			memcpy(d.data(), shape, 8);
			Msg v = value_from(ValueName{ v_hidden, 0, 0, step }, d, src);
			v.h.pos = pos;
			v.h.T = 1;
			return v;
		};
		auto handoff = [&](int32_t step) {	// stage 0's handoff partial sums of a step, pushed by nodes 4 and 5 (after
							// what it hands on: before it, they would show that one passed)
			for (int q : { 0, 1 })
				for (const Msg &v : datagrams(handoff_from(q, step, step, 1, 4 + q), 2))
					n.message(++b.t, Msg(v));
		};
		const ValueName h0{ v_hidden, 0, 0, 0 };
		CHECK(!c.computing().on() && std::count(c.wait().values().begin(), c.wait().values().end(), h0) == 1);
		b.fresh();
		b.said(2, { h0 }, name_have, 1);	// node 2 does not push it here: its push awaited missing_timeout_ms (Pull)
		CHECK(pulls_of(b.io).empty());
		n.tick(b.t + ms_ns(b.set.missing_timeout_ms));	// then pulled from node 2
		const auto p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 2 && p[0].second[0].how == PullMode::all && !d.catching.catching_up());
		b.fresh();
		for (const Msg &v : datagrams(hidden(0, 0, 2), 2))
			n.message(++b.t, Msg(v));
		handoff(0);
		CHECK(c.computing().on() && c.computing().step() == 0 && !d.catching.catching_up() && n.counts().catch_ups == 0);
		CHECK(told_catching(b, 2).empty() && !catching_up(n, d, 6));
		auto done = [&](int32_t step, int32_t token) {
			StepResult d;
			d.has_token = true;
			d.token = token;
			n.done(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version(), step, std::move(d));
		};
		b.fresh();
		n.message(++b.t, kv_cache_from(2, 2, make_attempt(1, -1), 0, Snapshot{ 1, 7, 1, {} }));	// it takes node 2's KV cache
		// after step 0, the one it computes: its record told at once
		CHECK(c.kv_cache().done() == 0 && !c.computing().on());
		CHECK(d.catching.catching_up() && n.counts().catch_ups == 1 && told_catching(b, 2) == std::vector<bool>{ true });
		CHECK(catching_up(n, d, 6));
		const ValueName h1{ v_hidden, 0, 0, 1 };
		CHECK(!c.computing().on() && std::count(c.wait().values().begin(), c.wait().values().end(), h1) == 1);
		b.said(2, { h1 }, name_have, 1);
		b.fresh();
		b.t += ms_ns(b.set.missing_timeout_ms);	// nothing has come since step 0's input came
		n.tick(b.t);
		std::vector<std::pair<int, PullItem>> p1;	// the handoff partial sums, of which nothing came, asked about besides
		for (const auto &[x, ws] : pulls_of(b.io))
			for (const PullItem &w : ws)
				if (w.name == h1)
					p1.push_back({ x, w });
		CHECK(p1.size() == 1 && p1[0].first == 2 && p1[0].second.how == PullMode::all);
		for (const Msg &v : datagrams(hidden(1, 1, 2), 2))	// step 1's input, pulled whole: still catching up
			n.message(++b.t, Msg(v));
		handoff(1);
		CHECK(c.computing().on() && c.computing().step() == 1 && d.catching.catching_up() && !d.catching.caught_up());
		b.fresh();
		n.tick(b.t += 2 * S);		// its next records: still catching up
		CHECK(all_say(told_catching(b, 2), true) && d.catching.catching_up());
		b.told(2, 2, true, 1);		// node 2's record renewed, level with this node
		for (const Msg &v : datagrams(hidden(2, 2, 0), 2))	// step 2's input, pushed
			n.message(++b.t, Msg(v));
		handoff(2);
		done(1, 8);
		CHECK(c.computing().on() && c.computing().step() == 2 && d.catching.catching_up() && d.catching.caught_up() && catching_up(n, d, 6));
		b.fresh();
		n.tick(b.t += 2 * S);		// its next records: caught up
		CHECK(all_say(told_catching(b, 2), false) && !d.catching.catching_up() && !catching_up(n, d, 6));
	}
	{	// an attempt's start: node 0 ready on shard 0 (the load's record), none of its records of the attempt yet
		Layout layout = ring_layout(2, 2, 8, 2);
		Settings set = settings_for_tests();
		FakeIo io;
		TestNode n(layout, default_link, set, 4, io);
		n.start(1 * S, 1, layout.stores[4]);
		n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
		NodeRecord r;
		r.shard = 0;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = 1;
		n.message(2 * S, record_msg(r, 0, rec_ready));
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		n.message(2 * S + 1, request_msg(q, make_attempt(1, -1), 8));
		const RequestDelivery &d = n.requests().at(1);
		auto order = [&] { return groups_of(n, d).pool(0); };
		CHECK(order() == V({ 0, 4 }));
		r.counter = 2;
		n.message(3 * S, record_msg(r, 0));	// still none of the attempt: node 0 still counts
		n.tick(4 * S);
		CHECK(order() == V({ 0, 4 }));
		n.tick(4 * S + 1);		// two poll periods: it does not take part
		CHECK(order() == V({ 4 }));
	}
}

// Where a value made on a shard is pushed (route), on 3 stages of 2 shards: stage 0 is shards 0 and 1, stage 1 shards 2
// and 3, the last stage shards 4 and 5; shard 4 is stage 0's partner, shard 5 stage 1's. A partial sum and a slice of the
// sum to the stage; the sum whole to the shard; the head's partial sum to the partner; what the stage hands on to the next stage's shard of this
// rank; the head's input to the stages this shard is the partner of.
TEST(routes)
{
	const Layout layout = ring_layout(3, 2, 12, 2);
	const uint8_t H = head_allreduce;
	auto A = [](uint8_t j, int q, int i, uint8_t s = 0) { return ValueName{ v_partial, j, q, i, s }; };
	auto Sum = [](uint8_t j, int g, int i, uint8_t s = 0) { return ValueName{ v_sum, j, g, i, s }; };
	auto Hid = [](int g, int i) { return ValueName{ v_hidden, 0, g, i }; };
	auto to = [&](const ValueName &n, int here) {
		const Route x = route(n, layout, here);
		return std::make_pair(x.to_shard, x.to);
	};
	using R = std::pair<bool, std::vector<int32_t>>;
	CHECK(to(A(0, 2, 5), 2) == R(false, { 1 }) && to(Sum(0, 1, 5, 1), 2) == R(false, { 1 }));
	CHECK(to(Sum(0, 1, 5), 2) == R(true, { 2 }));
	CHECK(to(A(H, 2, 5), 2) == R(true, { 5 }) && to(Hid(1, 5), 2) == R(true, { 4 }));
	CHECK(to(Hid(2, 5), 4) == R(false, { 0 }) && to(Hid(2, 5), 5) == R(false, { 1 }));
}
