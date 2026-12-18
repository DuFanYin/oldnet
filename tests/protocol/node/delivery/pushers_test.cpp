// Tests of who pushes what a shard makes, to whom (protocol/node/delivery/pushers.h).
#include <cstring>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace base;
using namespace protocol;

// The nodes of a shard that push what they compute: the `pushers` lowest numbered of those there
// whose records say a usable state in this attempt; any node while its pushes are not arriving
void test_pusher()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// shard 0; node 0 is on shard 0 too
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(2 * S, request_msg(q, make_attempt(2, -1), 8));
	const NodeRequest &c = n.requests().at(1);
	uint32_t counter = 0;
	auto told = [&](uint64_t t, uint64_t attempt, bool usable) {
		NodeRecord r;
		r.shard = 0;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, attempt, usable ? -1 : NO_STATE, usable } };
		n.message(t, record_msg(r, 0));
	};
	CHECK(pushes_by_record(n, c));		// nobody before it
	told(3 * S, make_attempt(2, -1), true);
	CHECK(!pushes_by_record(n, c));
	told(4 * S, make_attempt(2, -1), false);
	CHECK(pushes_by_record(n, c));		// node 0 cannot go on
	told(5 * S, make_attempt(1, -1), true);
	CHECK(pushes_by_record(n, c));		// ... in this attempt
	told(6 * S, make_attempt(2, -1), true);
	ProtocolTest::client_heard(n, 1, 6 * S);
	n.tick(6 * S + 1);
	CHECK(!pushes_by_record(n, c));
	ProtocolTest::client_heard(n, 1, 11 * S);
	n.tick(11 * S);
	CHECK(pushes_by_record(n, c));		// silent for gone_ms: not there
	told(12 * S, make_attempt(2, -1), true);
	CHECK(!pushes_by_record(n, c));
	set.pushers = 2;
	CHECK(pushes_by_record(n, c));
	set.pushers = 0;
	CHECK(!pushes_by_record(n, c));
}

// A shard's pushing shared by kind: of its usable nodes by the records, the lowest-numbered pushes its partial sums
// and tokens, the highest-numbered what its stage hands on and its checkpoints; one alone, everything; one more than
// a step short of the farthest does not count
void test_push_by_kind()
{
	TestBed b;	// nodes 0, 1 and 5 told usable
	NodeRequest &c = ProtocolTest::requests(*b.n).at(1);
	Node &n = *b.n;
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
	ProtocolTest::done(c.state) = 5;
	b.told(0, 0, true, 5);
	ProtocolTest::done(c.state) = 8;
	CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 4, true) && pushes_by_record(n, c, 0, false) && !pushes_by_record(n, c, 0, true));
	b.told(0, 0, true, 6);	// told when this node was two farther: node 0 behind, node 4 pushes everything of shard 0
	CHECK(pushes_by_record(n, c) && pushes_by_record(n, c, 4, true) && !pushes_by_record(n, c, 0, false));
	b.told(0, 0, true, 10);	// told two farther than this node: node 4 behind, node 0 pushes everything
	CHECK(!pushes_by_record(n, c) && !pushes_by_record(n, c, 4, true) && pushes_by_record(n, c, 0, false) && pushes_by_record(n, c, 0, true));
	ProtocolTest::done(c.state) = 9;	// a step short now: the kinds shared again
	CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 4, true));
	b.told(0, 0, false);	// node 0's state not usable: node 4 pushes everything of shard 0
	CHECK(pushes_by_record(n, c, 4, false) && pushes_by_record(n, c, 4, true) && pushes_by_record(n, c));
	b.told(5, 1, false);	// shard 1: node 1 alone
	CHECK(pushes_by_record(n, c, 1, false) && pushes_by_record(n, c, 1, true));
}

// Who pushes a step's value: of the shard's usable nodes, those not behind by the evidence. A node catching up (it took
// a state) is behind: of itself at once, of another by its state request and its record's bit, until a record of it
// taken later says otherwise. An input pulled whole neither begins catching up nor ends it. One that begins to catch
// up tells its record at once; one that caught up counts itself behind until its next record has said so. At an
// attempt's start a node ready on the shard counts before its record of the attempt has come, for two poll periods.
void test_pusher_by_evidence()
{
	auto told_catching = [](const FakeIo &io, int x) {	// the records this node told node x: catching up or not
		std::vector<bool> out;
		for (const RequestStatus &s : told_status(io, x))
			out.push_back(s.catching);
		return out;
	};
	{	// node 0, the lowest-numbered of shard 0, and node 4 (this node)
		TestBed b;
		NodeRequest &c = ProtocolTest::requests(*b.n).at(1);
		Node &n = *b.n;
		CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 4, true) && pushes_by_record(n, c, 0, false));
		Msg q = make_msg((uint16_t)K_STATE_REQ, 1, (uint32_t)NO_STATE, 0, 0);	// node 0 asks its shard for a state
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
		// this node takes node 0's state: its record told at once; node 0 pushes everything of shard 0
		n.message(++b.t, state_from(0, 0, make_attempt(1, -1), 0, Snapshot{ 1, 7, 1, {} }));
		CHECK(c.state.done() == 0 && n.counts().catch_ups == 1);
		CHECK(told_catching(b.io, 0) == std::vector<bool>{ true });
		CHECK(!pushes_by_record(n, c, 4, true) && !pushes_by_record(n, c) && pushes_by_record(n, c, 0, true) && pushes_by_record(n, c, 0, false));
		b.io.out.clear();
		n.message(++b.t, state_from(0, 0, make_attempt(1, -1), 1, Snapshot{ 1, 7, 2, {} }));	// catching up already: nothing told again
		CHECK(c.state.done() == 1 && n.counts().catch_ups == 1 && told_catching(b.io, 0).empty());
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
		CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 0, false) && n.contacts().there(0, n.clock().now()));
		n.tick(t0 + 5 * p / 2 + 1);
		CHECK(pushes_by_record(n, c) && !pushes_by_record(n, c, 0, false) && n.contacts().there(0, n.clock().now()));
		b.t = t0 + 5 * p / 2 + 2;
		b.told(0, 0, true);
		CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 0, false));
	}
	{	// node 6 (shard 2, stage 1) pulls step 0's input whole from node 2, the other node of its shard: not catching
		// up by that (its push did not come, which a cut from the pusher does to a node level with the others). Then
		// it takes a state: catching up; step 1's input pulled whole does not end it; step 2's input pushed does,
		// and it counts itself behind until its next record says so
		TestBed b(6);
		NodeRequest &c = ProtocolTest::requests(*b.n).at(1);
		Node &n = *b.n;
		b.told(2, 2, true);
		CHECK(pushes_by_record(n, c, 6, true) && !pushes_by_record(n, c, 2, true));
		auto hidden = [&](int32_t step, int32_t pos, int src) {
			std::vector<char> d(14, 1);
			const int32_t shape[2] = { c.shape.M(), c.shape.last() };
			memcpy(d.data(), shape, 8);
			Msg v = value_from(ValueName{ V_HIDDEN, 0, 0, step }, d, src);
			v.h.pos = pos;
			v.h.T = 1;
			return v;
		};
		const ValueName h0{ V_HIDDEN, 0, 0, 0 };
		CHECK(!c.computing.on() && std::count(c.wait.values().begin(), c.wait.values().end(), h0) == 1);
		b.io.out.clear();
		b.said(2, { h0 }, NAME_HAVE, 1);	// pulled at once: no other answer is awaited
		const auto p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 2 && p[0].second[0].how == WANT_ALL && ProtocolTest::pulled(c.state) == 0 && !c.state.catching_up());
		b.io.out.clear();
		for (const Msg &v : pieces_of(hidden(0, 0, 2), 2))
			n.message(++b.t, Msg(v));
		CHECK(c.computing.on() && c.computing.step() == 0 && !c.state.catching_up() && n.counts().catch_ups == 0);
		CHECK(told_catching(b.io, 2).empty() && pushes_by_record(n, c, 6, true) && !pushes_by_record(n, c, 2, true));
		auto done = [&](int32_t step, int32_t token) {
			StepResult d;
			d.has_token = true;
			d.token = token;
			n.done(++b.t, n.membership().load_epoch(), 1, c.state.version(), step, std::move(d));
		};
		b.io.out.clear();
		n.message(++b.t, state_from(2, 2, make_attempt(1, -1), 0, Snapshot{ 1, 7, 1, {} }));	// it takes node 2's state
		// after step 0, the one it computes: its record told at once
		CHECK(c.state.done() == 0 && !c.computing.on());
		CHECK(c.state.catching_up() && n.counts().catch_ups == 1 && told_catching(b.io, 2) == std::vector<bool>{ true });
		CHECK(!pushes_by_record(n, c, 6, true) && pushes_by_record(n, c, 2, true));
		const ValueName h1{ V_HIDDEN, 0, 0, 1 };
		CHECK(!c.computing.on() && std::count(c.wait.values().begin(), c.wait.values().end(), h1) == 1);
		b.said(2, { h1 }, NAME_HAVE, 1);
		b.io.out.clear();
		b.t += ms_ns(b.set.quiet_ms);	// the link quiet since step 0's input came
		n.tick(b.t);
		const auto p1 = pulls_of(b.io);
		CHECK(p1.size() == 1 && p1[0].first == 2 && p1[0].second[0].how == WANT_ALL && ProtocolTest::pulled(c.state) == 1);
		for (const Msg &v : pieces_of(hidden(1, 1, 2), 2))	// step 1's input, pulled whole: still catching up
			n.message(++b.t, Msg(v));
		CHECK(c.computing.on() && c.computing.step() == 1 && c.state.catching_up() && !c.state.caught_up() && !pushes_by_record(n, c, 6, true));
		b.io.out.clear();
		n.tick(b.t + 2 * S);		// its next record: still catching up
		CHECK(told_catching(b.io, 2) == std::vector<bool>{ true } && c.state.catching_up());
		b.t += 2 * S;
		b.told(2, 2, true, 1);		// node 2's record renewed, level with this node
		for (const Msg &v : pieces_of(hidden(2, 2, 0), 2))	// step 2's input, pushed
			n.message(++b.t, Msg(v));
		done(1, 8);
		CHECK(c.computing.on() && c.computing.step() == 2 && c.state.catching_up() && c.state.caught_up() && !pushes_by_record(n, c, 6, true));
		b.io.out.clear();
		n.tick(b.t + 2 * S);		// its next record: caught up
		CHECK(told_catching(b.io, 2) == std::vector<bool>{ false } && !c.state.catching_up() && pushes_by_record(n, c, 6, true) && !pushes_by_record(n, c, 2, true));
	}
	{	// an attempt's start: node 0 ready on shard 0 (the load's record), none of its records of the attempt yet
		Layout lay = ring_layout(2, 2, 8, 2, 0);
		Settings set = settings_for_tests();
		set.assign_guard = false;
		FakeIo io;
		Node n(lay, default_link, set, 4, io, io);
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.membership().load_epoch(), true);
		NodeRecord r;
		r.shard = 0;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = 1;
		n.message(2 * S, record_msg(r, 0, REC_READY));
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

// Each domain its pusher (pushing.cpp, pushes_to): 2 stages of 2 shards, 8 nodes, a domain a replica (nodes 0-3,
// 4-7). Node 4 on shard 0, the lowest of its shard in domain 1 though not of the shard (node 0 is): it multicasts
// shard 0's partial sums in domain 1 and sends node 1 none (domain 0: node 0 pushes there). Node 0 told not
// usable: node 4 is the shard's pusher too, and node 1 gets a copy. The takers wait by the same rule: node 5
// (domain 1) for node 4's push while node 4 is usable, else for node 0's.
void test_push_by_domain()
{
	for (const bool zero : { true, false }) {	// node 0 usable
		TestBed b(4, { 0, 0, 0, 0, 1, 1, 1, 1 });
		Node &n = *b.n;
		if (!zero)
			b.told(0, 0, false);
		const NodeRequest &c = b.c();
		b.io.out.clear();
		n.partial_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3, 1, 1 });
		CHECK(b.io.mc.size() == 3);	// to node 5, in its domain (two pieces, the last twice)
		CHECK(b.io.out.size() == (zero ? 0u : 3u) &&
		      (zero || (b.io.out[0].first == 1 && b.io.out[1].first == 1 && b.io.out[2].first == 1)));
		CHECK(n.counts().pushed_away == (zero ? 0u : 1u));
	}
	const ValueName a0{ V_PARTIAL, 0, 0, 0 };
	for (const bool four : { true, false }) {	// node 4 usable
		TestBed b(5, { 0, 0, 0, 0, 1, 1, 1, 1 });
		b.told(4, 0, four);
		CHECK(pusher_of(b.c(), 4, a0, b.n->membership().facts()) == four && pusher_of(b.c(), 0, a0, b.n->membership().facts()) == !four);
	}
}

// What goes one by one has the shard's pushers whatever the domains (pushers.cpp, pushes_to): the same 8 nodes,
// a domain a replica. What stage 0's shard 0 hands on is pushed by its highest-numbered candidate, node 4 (domain 1),
// to shard 2's nodes in both domains (nodes 2 and 6), not by node 0 to domain 0's: else each domain would be a
// pipeline of its own. Node 2 (domain 0) waits for node 4's. Node 4 not usable: node 0 pushes to both. Which values go
// by multicast (ValueRoles::multicast), and so by each domain's pusher: the all-reduces', and the last stage's output.
void test_push_one_by_one_across_domains()
{
	const ValueName h0{ V_HIDDEN, 0, 0, 0 };
	const std::vector<int> takers{ 2, 6 };
	for (const bool four : { true, false }) {	// node 4 usable
		TestBed b(0, { 0, 0, 0, 0, 1, 1, 1, 1 });
		b.told(4, 0, four);
		const NodeFacts &f = b.n->membership().facts();
		CHECK(pushed_by(b.c(), 0, h0, takers, f) == (four ? std::vector<int>{} : takers));
		CHECK(pushed_by(b.c(), 4, h0, takers, f) == (four ? takers : std::vector<int>{}));
	}
	{
		TestBed b(2, { 0, 0, 0, 0, 1, 1, 1, 1 });
		b.told(4, 0, true);
		const NodeFacts &f = b.n->membership().facts();
		CHECK(pusher_of(b.c(), 4, h0, f) && !pusher_of(b.c(), 0, h0, f));
	}
	TestBed b(0, { 0, 0, 0, 0, 1, 1, 1, 1 });
	const ValueRoles r(b.lay, 0);
	CHECK(!r.multicast(h0) && r.multicast(ValueName{ V_HIDDEN, 0, 1, 0 }));	// stage 1 is the last
	CHECK(r.multicast(ValueName{ V_PARTIAL, 0, 0, 0 }) && !r.multicast(ValueName{ V_PARTIAL, 0, 0, 0, 1 }) &&
	      r.multicast(ValueName{ V_SUM, 0, 0, 0 }) && r.multicast(ValueName{ V_SUM, 0, 0, 0, 1 }));
	// shard 0's slice of rank 1 goes one by one, to shard 1's nodes 1 and 5: from both its nodes (Settings::
	// slice_pushers) to both, whatever the domains (each to its own domain's alone, before)
	b.told(4, 0, true);
	const NodeFacts &f = b.n->membership().facts();
	const ValueName s1{ V_PARTIAL, 0, 0, 0, 2 };
	CHECK(pushed_by(b.c(), 0, s1, { 1, 5 }, f) == (std::vector<int>{ 1, 5 }) &&
	      pushed_by(b.c(), 4, s1, { 1, 5 }, f) == (std::vector<int>{ 1, 5 }));
	CHECK(!r.multicast(ValueName{ V_PARTIAL, HEAD_ALLREDUCE, 0, 0 }) && r.multicast(ValueName{ V_PARTIAL, HEAD_ALLREDUCE, 2, 0 }));
	CHECK(!r.multicast(ValueName{ V_TOKEN, 0, 0, 0 }) && !r.multicast(ValueName{ V_CHECKPOINT, 0, 0, 0 }));
}
