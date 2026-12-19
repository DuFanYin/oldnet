// Tests of who pushes what a shard makes, to whom (protocol/node/delivery/pushing_nodes.h).
#include <cstring>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace protocol;

// The nodes of a shard that push what they compute: the `pushing nodes` lowest numbered of those there
// whose records say a KV cache that can progress in this attempt; any node while its pushes are not arriving
TEST(pusher)
{
	Layout layout = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(layout, default_link, set, 4, io, io, io, io);	// shard 0; node 0 is on shard 0 too
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(2 * S, request_msg(q, make_attempt(2, -1), 8));
	const NodeRequest &c = n.requests().at(1);
	uint32_t counter = 0;
	auto told = [&](uint64_t t, uint64_t attempt, bool can_progress) {
		NodeRecord r;
		r.shard = 0;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, attempt, can_progress ? -1 : no_step, can_progress } };
		n.message(t, record_msg(r, 0));
	};
	CHECK(pushes_by_record(n, c));		// nobody before it
	told(3 * S, make_attempt(2, -1), true);
	CHECK(!pushes_by_record(n, c));
	told(4 * S, make_attempt(2, -1), false);
	CHECK(pushes_by_record(n, c));		// node 0 cannot progress
	told(5 * S, make_attempt(1, -1), true);
	CHECK(pushes_by_record(n, c));		// ... in this attempt
	told(6 * S, make_attempt(2, -1), true);
	n.message(6 * S, poll_msg(1, make_attempt(2, -1)));	// its coordinator polls: it does not take its role over
	n.tick(6 * S + 1);
	CHECK(!pushes_by_record(n, c));
	n.message(11 * S, poll_msg(1, make_attempt(2, -1)));
	n.tick(11 * S);
	CHECK(pushes_by_record(n, c));		// silent for failure_timeout_ms: failed
	told(12 * S, make_attempt(2, -1), true);
	CHECK(!pushes_by_record(n, c));
	set.pushing_nodes = 2;
	CHECK(pushes_by_record(n, c));
	set.pushing_nodes = 0;
	CHECK(!pushes_by_record(n, c));
}

// A shard's pushing shared by kind: of its nodes able to progress by the records, the lowest-numbered pushes its partial sums
// and tokens, the highest-numbered what its stage hands on and its checkpoints; one alone, everything. One catching up, or
// that told it is later than the least late of those not catching up by more than missing_timeout_ms, does not count
// while another does; this node judges itself by what it told, as the others do
TEST(push_by_kind)
{
	TestBed b(4, {}, 2, { 70, 71, 72, 73, 74 });	// nodes 0, 1 and 5 told it can progress; the tokens of steps 0 .. 4 had
	const NodeRequest &c = b.c();
	Node &n = *b.n;
	auto shared = [&](int lo, int hi) {	// lo pushes the partial sums, hi what the stage hands on
		return pushes_by_record(n, c, lo, false) && !pushes_by_record(n, c, lo, true) && pushes_by_record(n, c, hi, true) &&
		       !pushes_by_record(n, c, hi, false);
	};
	auto all = [&](int x, int y) {	// x pushes everything of its shard, y nothing
		return pushes_by_record(n, c, x, false) && pushes_by_record(n, c, x, true) && !pushes_by_record(n, c, y, false) &&
		       !pushes_by_record(n, c, y, true);
	};
	CHECK(shared(0, 4) && shared(1, 5) && !pushes_by_record(n, c));
	b.told(1, 1, true, 1, false, 300);	// node 1 told it is 300 ms late: node 5 pushes everything of shard 1
	CHECK(all(5, 1));
	b.told(5, 1, true, 1, false, 290);	// node 5 as late but 10 ms, within the missing timeout: the kinds shared
	CHECK(shared(1, 5));
	b.told(5, 1, true, 1, false, 279);	// 21 ms: node 1 behind again
	CHECK(all(5, 1));
	b.told(1, 1, true, 1, true);	// node 1 catching up: node 5 the least late of those that are not
	CHECK(all(5, 1));
	b.told(1, 1, true, 1);	// node 1 caught up, not late: node 5 behind it
	CHECK(all(1, 5));
	b.told(5, 1, true, 1);
	CHECK(shared(1, 5));
	// of this node's shard: node 0 did step 1 300 ms before this node; this node counts by what it told, from its poll
	// period on, as node 0 and the takers do
	b.step_to(1);
	b.t = c.kv_cache.done_at(1) + ms_ns(400) - 1;
	b.told(0, 0, true, 1, false, 0, 700);
	CHECK(lateness(n, c) == 300 && c.kv_cache.late_ms() == 0 && shared(0, 4));
	n.tick(b.t + ms_ns(b.set.poll_ms));
	CHECK(c.kv_cache.late_ms() == 300 && all(0, 4) && !pushes_by_record(n, c));
	// node 0 did step 2 after this node: told at the next poll period, the kinds shared again
	b.t = n.clock().now();
	b.step_to(2);
	b.told(0, 0, true, 2, false, 0, 0);
	n.tick(b.t + ms_ns(b.set.poll_ms));
	CHECK(c.kv_cache.late_ms() == 0 && shared(0, 4));
	b.told(0, 0, false);	// node 0's KV cache unable to progress: node 4 pushes everything of shard 0
	CHECK(pushes_by_record(n, c, 4, false) && pushes_by_record(n, c, 4, true) && pushes_by_record(n, c));
	b.told(1, 1, true, 1);
	b.told(5, 1, false);	// shard 1: node 1 alone
	CHECK(pushes_by_record(n, c, 1, false) && pushes_by_record(n, c, 1, true));
}

// How late a node is (lateness): how much later than another node of its shard it did the step that node last told it
// did (its record says how long before it told it), or, not done yet, by now; the latest of the shard's nodes whose
// records are renewed and say able to progress. A step it did first, or a step or more before the other's told one (not
// among those whose times it keeps), it is not late on. Measured when it tells its neighbours and told from then on, its
// records saying how long before each it did its step
TEST(lateness_by_step_times)
{
	TestBed b(4, {}, 2, { 70, 71, 72, 73, 74, 75 });	// node 0 the other node of this node's shard
	const NodeRequest &c = b.c();
	Node &n = *b.n;
	CHECK(lateness(n, c) == 0);
	b.step_to(1);
	b.t = c.kv_cache.done_at(1) + ms_ns(400) - 1;
	b.told(0, 0, true, 1, false, 0, 700);	// node 0 did step 1 300 ms before this node
	CHECK(lateness(n, c) == 300);
	b.told(0, 0, false, 1, false, 0, 700);	// unable to progress: not counted
	CHECK(lateness(n, c) == 0);
	b.told(0, 0, true, 3, false, 0, 50);	// node 0 did step 3 50 ms ago, this node not yet: late by now
	const uint64_t at = n.clock().now();
	CHECK(lateness(n, c) == 50);
	b.t = at + ms_ns(20) - 2;
	b.step_to(3);	// steps 2 and 3: step 3 70 ms after node 0
	CHECK(c.kv_cache.done_at(3) == at + ms_ns(20) && lateness(n, c) == 70);
	b.told(0, 0, true, 3, false, 0, 0);	// node 0 did step 3 after this node: not late
	CHECK(lateness(n, c) == 0);
	b.step_to(5);
	b.told(0, 0, true, 1, false, 0, 0);	// step 1, four before this node's: its time not kept, not late
	CHECK(c.kv_cache.done_at(1) == 0 && lateness(n, c) == 0);
	b.t = at + ms_ns(100) - 1;
	b.told(0, 0, true, 3, false, 0, 700);	// step 3 600 ms before node 0 told it: 620 before this node did it
	CHECK(lateness(n, c) == 620 && c.kv_cache.late_ms() == 0);
	b.io.out.clear();
	n.tick(b.t + ms_ns(b.set.poll_ms));	// told at its poll period
	const std::vector<RequestStatus> s = told_status(b.io, 0);
	CHECK(c.kv_cache.late_ms() == 620 && s.size() == 1 && s[0].late_ms == 620 && s[0].done == 5 &&
	      s[0].done_ago_ms == (int32_t)((n.clock().now() - c.kv_cache.done_at(5)) / 1000000));
}

// Who pushes a step's value: of the shard's nodes able to progress, those not behind by the evidence. A node catching up (it took
// a KV cache) is behind: of itself at once, of another by its KV cache request and its record's bit, until a record of it
// taken later says otherwise. An input pulled whole neither begins catching up nor ends it. One that begins to catch
// up tells its record at once; one that caught up counts itself behind until its next record has said so. At an
// attempt's start a node ready on the shard counts before its record of the attempt has come, for two poll periods.
TEST(pusher_by_evidence)
{
	auto told_catching = [](const FakeIo &io, int x) {	// the records this node told node x: catching up or not
		std::vector<bool> out;
		for (const RequestStatus &s : told_status(io, x))
			out.push_back(s.catching);
		return out;
	};
	{	// node 0, the lowest-numbered of shard 0, and node 4 (this node)
		TestBed b;
		const NodeRequest &c = b.c();
		Node &n = *b.n;
		CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 4, true) && pushes_by_record(n, c, 0, false));
		Msg q = make_msg(MsgKind::kv_cache_ask, 1, (uint32_t)no_step, 0, 0);	// node 0 asks its shard for a KV cache
		q.h.src = 0;
		q.h.from = 0;
		q.h.attempt = make_attempt(1, -1);
		n.message(++b.t, std::move(q));
		CHECK(catching_up(n, c, 0) && pushes_by_record(n, c) && pushes_by_record(n, c, 4, true) && !pushes_by_record(n, c, 0, false));
		b.told(0, 0, true, -1, true);	// its record says so
		CHECK(catching_up(n, c, 0) && pushes_by_record(n, c) && !pushes_by_record(n, c, 0, false));
		b.told(0, 0, true);		// caught up
		CHECK(!catching_up(n, c, 0) && !pushes_by_record(n, c) && pushes_by_record(n, c, 0, false) && !pushes_by_record(n, c, 0, true));
		b.io.out.clear();
		// this node takes node 0's KV cache: its record told at once; node 0 pushes everything of shard 0
		n.message(++b.t, kv_cache_from(0, 0, make_attempt(1, -1), 0, Snapshot{ 1, 7, 1, {} }));
		CHECK(c.kv_cache.done() == 0 && n.counts().catch_ups == 1);
		CHECK(told_catching(b.io, 0) == std::vector<bool>{ true });
		CHECK(!pushes_by_record(n, c, 4, true) && !pushes_by_record(n, c) && pushes_by_record(n, c, 0, true) && pushes_by_record(n, c, 0, false));
		b.io.out.clear();
		n.message(++b.t, kv_cache_from(0, 0, make_attempt(1, -1), 1, Snapshot{ 1, 7, 2, {} }));	// catching up already: nothing told again
		CHECK(c.kv_cache.done() == 1 && n.counts().catch_ups == 1 && told_catching(b.io, 0).empty());
		b.told(0, 0, true, 1, true);	// both catching up, at one step: it counts for neither
		CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 4, true) && pushes_by_record(n, c, 0, false));
	}
	{	// node 0's record not renewed for two and a half poll periods (it missed its periodic record twice: killed, cut,
		// stopped): no longer a candidate, for this node and for those that ask who pushes alike; renewed, it is again
		TestBed b;
		const NodeRequest &c = b.c();
		Node &n = *b.n;
		b.told(0, 0, true);
		const uint64_t t0 = b.t, p = ms_ns(b.set.poll_ms);
		n.tick(t0 + 5 * p / 2);
		CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 0, false) && contacts_of(n).alive(0, n.clock().now()));
		n.tick(t0 + 5 * p / 2 + 1);
		CHECK(pushes_by_record(n, c) && !pushes_by_record(n, c, 0, false) && contacts_of(n).alive(0, n.clock().now()));
		b.t = t0 + 5 * p / 2 + 2;
		b.told(0, 0, true);
		CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 0, false));
	}
	{	// node 6 (shard 2, stage 1) pulls step 0's input whole from node 2, the other node of its shard: not catching
		// up by that (its push did not come, which a cut from the pushing node does to a node level with the others). Then
		// it takes a KV cache: catching up; step 1's input pulled whole does not end it; step 2's input pushed does,
		// and it counts itself behind until its next record says so
		TestBed b(6);
		const NodeRequest &c = b.c();
		Node &n = *b.n;
		b.told(2, 2, true);
		CHECK(pushes_by_record(n, c, 6, true) && !pushes_by_record(n, c, 2, true));
		auto hidden = [&](int32_t step, int32_t pos, int src) {
			std::vector<char> d(14, 1);
			const int32_t shape[2] = { c.shape.M(), c.shape.last() };
			memcpy(d.data(), shape, 8);
			Msg v = value_from(ValueName{ v_hidden, 0, 0, step }, d, src);
			v.h.pos = pos;
			v.h.T = 1;
			return v;
		};
		const ValueName h0{ v_hidden, 0, 0, 0 };
		CHECK(!c.computing.on() && std::count(c.wait.values().begin(), c.wait.values().end(), h0) == 1);
		b.io.out.clear();
		b.said(2, { h0 }, name_have, 1);	// pulled at once: no other answer is awaited
		const auto p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 2 && p[0].second[0].how == PullMode::all && !c.kv_cache.catching_up());
		b.io.out.clear();
		for (const Msg &v : datagrams(hidden(0, 0, 2), 2))
			n.message(++b.t, Msg(v));
		CHECK(c.computing.on() && c.computing.step() == 0 && !c.kv_cache.catching_up() && n.counts().catch_ups == 0);
		CHECK(told_catching(b.io, 2).empty() && pushes_by_record(n, c, 6, true) && !pushes_by_record(n, c, 2, true));
		auto done = [&](int32_t step, int32_t token) {
			StepResult d;
			d.has_token = true;
			d.token = token;
			n.done(++b.t, n.assignment().load_epoch(), 1, c.kv_cache.version(), step, std::move(d));
		};
		b.io.out.clear();
		n.message(++b.t, kv_cache_from(2, 2, make_attempt(1, -1), 0, Snapshot{ 1, 7, 1, {} }));	// it takes node 2's KV cache
		// after step 0, the one it computes: its record told at once
		CHECK(c.kv_cache.done() == 0 && !c.computing.on());
		CHECK(c.kv_cache.catching_up() && n.counts().catch_ups == 1 && told_catching(b.io, 2) == std::vector<bool>{ true });
		CHECK(!pushes_by_record(n, c, 6, true) && pushes_by_record(n, c, 2, true));
		const ValueName h1{ v_hidden, 0, 0, 1 };
		CHECK(!c.computing.on() && std::count(c.wait.values().begin(), c.wait.values().end(), h1) == 1);
		b.said(2, { h1 }, name_have, 1);
		b.io.out.clear();
		b.t += ms_ns(b.set.missing_timeout_ms);	// nothing has come since step 0's input came
		n.tick(b.t);
		const auto p1 = pulls_of(b.io);
		CHECK(p1.size() == 1 && p1[0].first == 2 && p1[0].second[0].how == PullMode::all);
		for (const Msg &v : datagrams(hidden(1, 1, 2), 2))	// step 1's input, pulled whole: still catching up
			n.message(++b.t, Msg(v));
		CHECK(c.computing.on() && c.computing.step() == 1 && c.kv_cache.catching_up() && !c.kv_cache.caught_up() && !pushes_by_record(n, c, 6, true));
		b.io.out.clear();
		n.tick(b.t + 2 * S);		// its next record: still catching up
		CHECK(told_catching(b.io, 2) == std::vector<bool>{ true } && c.kv_cache.catching_up());
		b.t += 2 * S;
		b.told(2, 2, true, 1);		// node 2's record renewed, level with this node
		for (const Msg &v : datagrams(hidden(2, 2, 0), 2))	// step 2's input, pushed
			n.message(++b.t, Msg(v));
		done(1, 8);
		CHECK(c.computing.on() && c.computing.step() == 2 && c.kv_cache.catching_up() && c.kv_cache.caught_up() && !pushes_by_record(n, c, 6, true));
		b.io.out.clear();
		n.tick(b.t + 2 * S);		// its next record: caught up
		CHECK(told_catching(b.io, 2) == std::vector<bool>{ false } && !c.kv_cache.catching_up() && pushes_by_record(n, c, 6, true) && !pushes_by_record(n, c, 2, true));
	}
	{	// an attempt's start: node 0 ready on shard 0 (the load's record), none of its records of the attempt yet
		Layout layout = ring_layout(2, 2, 8, 2, 0);
		Settings set = settings_for_tests();
		FakeIo io;
		Node n(layout, default_link, set, 4, io, io, io, io);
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
		const NodeRequest &c = n.requests().at(1);
		CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 4, true) && pushes_by_record(n, c, 0, false));
		r.counter = 2;
		n.message(3 * S, record_msg(r, 0));	// still none of the attempt: node 0 still counts
		n.tick(4 * S);
		CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 0, false));
		n.tick(4 * S + 1);		// two poll periods: it does not take part
		CHECK(pushes_by_record(n, c) && !pushes_by_record(n, c, 0, false));
	}
}

// Each rack its pushing node (pushing.cpp, pushes_to): 2 stages of 2 shards, 8 nodes, a rack a copy of the model (nodes 0-3,
// 4-7). Node 4 on shard 0, the lowest of its shard in rack 1 though not of the shard (node 0 is): it multicasts
// shard 0's partial sums in rack 1 and sends node 1 none (rack 0: node 0 pushes there). Node 0 told not
// able to progress: node 4 is the shard's pushing node too, and node 1 gets a copy. The takers wait by the same rule: node 5
// (rack 1) for node 4's push while node 4 can progress, else for node 0's.
TEST(push_by_rack)
{
	for (const bool zero : { true, false }) {	// node 0 able to progress
		TestBed b(4, { 0, 0, 0, 0, 1, 1, 1, 1 });
		Node &n = *b.n;
		if (!zero)
			b.told(0, 0, false);
		const NodeRequest &c = b.c();
		b.io.out.clear();
		n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache.version(), 0, 0, { 3, 1, 1 });
		CHECK(b.io.mc.size() == 3);	// to node 5, in its rack (two pieces, the last twice)
		CHECK(b.io.out.size() == (zero ? 0u : 3u) &&
		      (zero || (b.io.out[0].first == 1 && b.io.out[1].first == 1 && b.io.out[2].first == 1)));
		CHECK(n.counts().pushed_away == (zero ? 0u : 1u));
	}
	const ValueName a0{ v_partial, 0, 0, 0 };
	for (const bool four : { true, false }) {	// node 4 able to progress
		TestBed b(5, { 0, 0, 0, 0, 1, 1, 1, 1 });
		b.told(4, 0, four);
		CHECK(pushes_value_here(b.c(), 4, a0, b.n->assignment().context()) == four && pushes_value_here(b.c(), 0, a0, b.n->assignment().context()) == !four);
	}
}

// What goes one by one has the shard's pushing nodes whatever the racks (pushing_nodes.cpp, pushes_to): the same 8 nodes,
// a rack a copy of the model. What stage 0's shard 0 hands on is pushed by its highest-numbered candidate, node 4 (rack 1),
// to shard 2's nodes in both racks (nodes 2 and 6), not by node 0 to rack 0's: else each rack would be a
// pipeline of its own. Node 2 (rack 0) waits for node 4's. Node 4 unable to progress: node 0 pushes to both. Which values go
// by multicast (ValueRoles::multicast), and so by each rack's pushing node: the all-reduces', and the last stage's output.
TEST(push_one_by_one_across_racks)
{
	const ValueName h0{ v_hidden, 0, 0, 0 };
	const std::vector<int> takers{ 2, 6 };
	for (const bool four : { true, false }) {	// node 4 able to progress
		TestBed b(0, { 0, 0, 0, 0, 1, 1, 1, 1 });
		b.told(4, 0, four);
		const NodeContext &f = b.n->assignment().context();
		CHECK(pushed_by(b.c(), 0, h0, takers, f) == (four ? std::vector<int>{} : takers));
		CHECK(pushed_by(b.c(), 4, h0, takers, f) == (four ? takers : std::vector<int>{}));
	}
	{
		TestBed b(2, { 0, 0, 0, 0, 1, 1, 1, 1 });
		b.told(4, 0, true);
		const NodeContext &f = b.n->assignment().context();
		CHECK(pushes_value_here(b.c(), 4, h0, f) && !pushes_value_here(b.c(), 0, h0, f));
	}
	TestBed b(0, { 0, 0, 0, 0, 1, 1, 1, 1 });
	const ValueRoles r(b.layout, 0);
	CHECK(!r.multicast(h0) && r.multicast(ValueName{ v_hidden, 0, 1, 0 }));	// stage 1 is the last
	CHECK(r.multicast(ValueName{ v_partial, 0, 0, 0 }) && !r.multicast(ValueName{ v_partial, 0, 0, 0, 1 }) &&
	      r.multicast(ValueName{ v_sum, 0, 0, 0 }) && r.multicast(ValueName{ v_sum, 0, 0, 0, 1 }));
	// shard 0's slice of rank 1 goes one by one, to shard 1's nodes 1 and 5: from both its nodes (Settings::
	// slice_pushing_nodes) to both, whatever the racks (each to its own rack's alone, before)
	b.told(4, 0, true);
	const NodeContext &f = b.n->assignment().context();
	const ValueName s1{ v_partial, 0, 0, 0, 2 };
	CHECK(pushed_by(b.c(), 0, s1, { 1, 5 }, f) == (std::vector<int>{ 1, 5 }) &&
	      pushed_by(b.c(), 4, s1, { 1, 5 }, f) == (std::vector<int>{ 1, 5 }));
	CHECK(!r.multicast(ValueName{ v_partial, head_allreduce, 0, 0 }) && r.multicast(ValueName{ v_partial, head_allreduce, 2, 0 }));
	CHECK(!r.multicast(ValueName{ v_token, 0, 0, 0 }) && !r.multicast(ValueName{ v_checkpoint, 0, 0, 0 }));
}

// A slice of a sum goes by multicast, from the shard's pushing node in each rack, and wants two copies (pushes_to,
// slice_pushing_nodes): where a rack has one node of the shard, the shard's pushing node in the next rack makes up the
// second, the racks in turn, the last's from the first; a rack with none has its copies from the shard's pushing nodes,
// as with one rack. Three racks, a copy of the model each (nodes 0-3, 4-7, 8-11; 2 stages of 2 shards). Shard 0's slice
// of stage 0's sum goes to shard 1's nodes 1, 5 and 9: from nodes 0 and 4, 4 and 8, 8 and 0. The whole sum, one copy,
// from each rack's own. Node 4 unable to progress: rack 1 has none, and gets the shard's two lowest-numbered's copies of
// the slice (0, 8) and the lowest's of the whole sum (0); rack 0 its second from the next rack that has one (8).
TEST(slice_second_copy_across_racks)
{
	Layout layout = ring_layout(2, 2, 12, 2, 0);
	layout.set_racks({ 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2 });
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(layout, default_link, set, 1, io, io, io, io);
	n.start(1 * S, 1, layout.stores[1]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	uint64_t t = 2 * S;
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(++t, request_msg(q, make_attempt(1, -1), 12));
	uint32_t counter = 0;
	auto told = [&](int x, bool can_progress) {
		NodeRecord r;
		r.shard = x % layout.S;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests.push_back(RequestStatus{ 1, make_attempt(1, -1), -1, can_progress });
		n.message(++t, record_msg(r, x));
	};
	for (int x : { 0, 4, 8, 5, 9 })
		told(x, true);
	const NodeRequest &c = n.requests().at(1);
	const NodeContext &f = n.assignment().context();
	const ValueName s1{ v_sum, 0, 0, 0, 1 }, whole{ v_sum, 0, 0, 0 };
	auto from = [&](const ValueName &v, int y) {	// the nodes of shard 0 that push v to node y
		std::vector<int> out;
		for (int x : { 0, 4, 8 })
			if (pushes_to(c, x, v, y, f))
				out.push_back(x);
		return out;
	};
	CHECK(from(s1, 1) == (std::vector<int>{ 0, 4 }) && from(s1, 5) == (std::vector<int>{ 4, 8 }) && from(s1, 9) == (std::vector<int>{ 0, 8 }));
	CHECK(from(whole, 1) == std::vector<int>{ 0 } && from(whole, 5) == std::vector<int>{ 4 } && from(whole, 9) == std::vector<int>{ 8 });
	told(4, false);
	CHECK(from(s1, 1) == (std::vector<int>{ 0, 8 }) && from(s1, 5) == (std::vector<int>{ 0, 8 }) && from(s1, 9) == (std::vector<int>{ 0, 8 }));
	CHECK(from(whole, 5) == std::vector<int>{ 0 } && from(whole, 1) == std::vector<int>{ 0 } && from(whole, 9) == std::vector<int>{ 8 });
}
