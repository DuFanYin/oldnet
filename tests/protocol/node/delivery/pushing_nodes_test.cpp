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
// and tokens, the highest-numbered what its stage hands on and its checkpoints; one alone, everything; one more than
// a step short of the farthest does not count
TEST(push_by_kind)
{
	TestBed b(4, {}, 2, { 70, 71, 72, 73, 74 });	// nodes 0, 1 and 5 told it can progress; the tokens of steps 0 .. 4 had
	const NodeRequest &c = b.c();
	Node &n = *b.n;
	auto step_to = [&](int32_t k) {	// this node computes the steps up to k
		while (c.kv_cache.done() < k) {
			CHECK(c.computing.on() && c.computing.step() == c.kv_cache.done() + 1);
			StepResult d;
			d.hidden = { 1 };
			n.done(++b.t, n.assignment().load_epoch(), 1, c.kv_cache.version(), c.computing.step(), std::move(d));
		}
	};
	CHECK(!pushes_by_record(n, c, 4, false) && pushes_by_record(n, c, 4, true) && pushes_by_record(n, c, 0, false) && !pushes_by_record(n, c, 0, true));
	CHECK(pushes_by_record(n, c, 1, false) && !pushes_by_record(n, c, 1, true) && pushes_by_record(n, c, 5, true) && !pushes_by_record(n, c, 5, false));
	CHECK(!pushes_by_record(n, c));
	b.told(5, 1, true, 3);
	b.told(1, 1, true, 1);	// node 1, told after node 5, more than a step short of it (catching up): node 5 pushes
				// everything of shard 1
	CHECK(!pushes_by_record(n, c, 1, false) && !pushes_by_record(n, c, 1, true) && pushes_by_record(n, c, 5, false) && pushes_by_record(n, c, 5, true));
	b.told(5, 1, true, 6);	// node 5 told later: node 1 may have gone on since its record, which is not taken as behind
	CHECK(pushes_by_record(n, c, 1, false) && !pushes_by_record(n, c, 1, true) && pushes_by_record(n, c, 5, true) && !pushes_by_record(n, c, 5, false));
	b.told(1, 1, true, 5);	// a step short, as records are when the nodes go together: the kinds shared still
	CHECK(pushes_by_record(n, c, 1, false) && !pushes_by_record(n, c, 1, true) && pushes_by_record(n, c, 5, true) && !pushes_by_record(n, c, 5, false));
	// of this node's shard: node 0 told the step this node had then; this node three steps farther since, node 0
	// counts all the same (the records of nodes that go together are short of what they have done since)
	step_to(1);
	b.told(0, 0, true, 1);
	step_to(4);
	CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 4, true) && pushes_by_record(n, c, 0, false) && !pushes_by_record(n, c, 0, true));
	b.told(0, 0, true, 2);	// told when this node was two farther: node 0 behind, node 4 pushes everything of shard 0
	CHECK(pushes_by_record(n, c) && pushes_by_record(n, c, 4, true) && !pushes_by_record(n, c, 0, false));
	b.told(0, 0, true, 6);	// told two farther than this node: node 4 behind, node 0 pushes everything
	CHECK(!pushes_by_record(n, c) && !pushes_by_record(n, c, 4, true) && pushes_by_record(n, c, 0, false) && pushes_by_record(n, c, 0, true));
	step_to(5);	// a step short now: the kinds shared again
	CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 4, true));
	b.told(0, 0, false);	// node 0's KV cache unable to progress: node 4 pushes everything of shard 0
	CHECK(pushes_by_record(n, c, 4, false) && pushes_by_record(n, c, 4, true) && pushes_by_record(n, c));
	b.told(5, 1, false);	// shard 1: node 1 alone
	CHECK(pushes_by_record(n, c, 1, false) && pushes_by_record(n, c, 1, true));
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
