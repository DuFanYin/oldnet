// Tests of pushing what a node made (protocol/node/pushing/pushing.h): in turn, to the late, to a stage.
#include <cstring>

#include "tests/protocol/harness.h"
#include "protocol/node/pushing/pushing.h"
#include "protocol/order.h"

using namespace protocol;

// What a stage hands on, pushed in pieces to two nodes of the next stage: each piece to each node before the next
// piece, the first saying when all of it to that node will have left this node's link up (its parity after both
// nodes' pieces: to the second, later); then their parity to each. A node that has such a piece takes the rest as in
// flight until then: it is not pulled before that time and missing_timeout_ms more, though the missing timeout passed,
// and is after.
TEST(push_in_turn)
{
	const uint64_t q = 20 * ns_per_ms;
	{
		TestBed b;	// node 4 pushes what shard 0 hands on to both nodes of shard 2 (node 0 unable to progress)
		b.link.up_mbit = 1;	// a piece's time on the link up: about half a millisecond
		b.told(0, 0, false);
		b.told(2, 2, true);
		b.told(6, 2, true);
		const NodeRequest &c = b.c();
		b.fresh();
		step_done(*b.n, ++b.t, 1, c.kv_cache().version(), 0, { 1, 2, 3 });
		b.settle();	// its pieces go at the link's pace: what they say was said as they were sent
		std::vector<std::pair<int, Msg>> v;
		for (const auto &[x, m] : b.io.sent())
			if (m.h.type == MsgKind::value)
				v.push_back({ x, m });
		const uint32_t k = ((uint32_t)v.size() - 2) / 2;	// its pieces, and their parity to each after all
		CHECK(k >= 3 && v.size() == 2 * k + 2 && b.n->counts().pushed == 2);
		CHECK(v[2 * k].first == 2 && v[2 * k].second.h.part == (k << 16 | parity_index) && v[2 * k + 1].first == 6 &&
		      v[2 * k + 1].second.h.part == (k << 16 | parity_index) && v[2 * k].second.data == v[2 * k + 1].second.data);
		CHECK(v[0].first == 2 && v[1].first == 6 && v[0].second.h.part == k << 16 && v[1].second.h.part == k << 16);
		CHECK(v[0].second.h.aux > 1 && v[1].second.h.aux > v[0].second.h.aux);
		uint64_t pieces = 0;	// the time of every piece but the parities on the link
		for (const auto &[x, m] : v)
			if ((m.h.part & 0xffff) != parity_index)
				pieces += b.link.up_ns(m.data.size());
		CHECK((uint64_t)(v[0].second.h.aux - 1) * ns_per_ms >= pieces);
		CHECK((v[0].second.h.flags & in_turn_flag) && (v[1].second.h.flags & in_turn_flag) && !(v[2].second.h.flags & in_turn_flag));
		for (uint32_t i = 1; i < k; i++)
			CHECK(v[2 * i].first == 2 && v[2 * i].second.h.part == (k << 16 | i) && v[2 * i + 1].first == 6 &&
			      v[2 * i + 1].second.h.part == (k << 16 | i));
	}
	{	// node 6 (shard 2, stage 1) waits for stage 0's step 0: its first piece, the rest in flight for 50 ms more (the
		// handoff partial sums it was given)
		TestBed b(6);
		const NodeRequest &c = b.c();
		for (int q : { 0, 1 })
			b.n->message(++b.t, handoff_from(q, 0, 0, 1, 4 + q));
		const ValueName h{ v_hidden, 0, 0, 0 };
		CHECK(!c.computing().on() && std::count(c.wait().values().begin(), c.wait().values().end(), h) == 1);
		std::vector<Msg> vs = datagrams(value_from(h, { 1, 2, 3, 4, 5, 6 }, 4), 2);
		vs[0].h.aux = 51;
		vs[0].h.flags |= in_turn_flag;
		b.fresh();
		const uint64_t t1 = b.t + 1;
		b.n->message(t1, Msg(vs[0]));
		b.n->tick(t1 + q + 1);		// the missing timeout passed: the rest not taken for missing
		b.n->tick(t1 + 50 * ns_per_ms + q - 1);
		CHECK(pulls_of(b.io).empty());
		b.n->tick(t1 + 50 * ns_per_ms + q);
		const auto p = pulls_of(b.io);
		CHECK(p.size() == 1 && p[0].first == 4 && p[0].second.size() == 1 && p[0].second[0].how == PullMode::these && p[0].second[0].name == h);
		CHECK(!p[0].second[0].wants(0) && p[0].second[0].wants(1) && p[0].second[0].wants(2));
	}
}

// Pushing to the late by its evidence's reach: a node that pushes shard 0's partial sums to nobody (node 4, a hot
// standby: node 5 unable to progress, one group, node 0's), pulled whole a partial sum it made long before by node 1
// that waited since before then, pushes to node 1 alone for two poll periods; to every node that takes them once most
// of them did so. A pull by a node that began to wait after the value should have come, by piece, or a question about a
// value larger than a datagram, is no evidence.
TEST(pushing_to_the_late_reach)
{
	TestBed b;
	b.told(0, 0, true);
	b.told(5, 1, false);
	const NodeRequest &c = b.c();
	const ValueName a0{ v_partial, 0, 0, 0 };
	b.n->partial_out(++b.t, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1 });
	const uint64_t born = b.t;
	CHECK(b.io.of_value(a0).empty() && !pushes_by_record(*b.n, b.d()));
	const uint64_t due = born + ms_ns(b.set.trip_ms) + 1 * ns_per_ms;
	b.n->message(due, pull_from({ want(a0, PullMode::all) }, 1, 0));		// began to wait later
	b.n->message(due + 1, pull_from({ want(a0, PullMode::ask) }, 1, 100));	// a question: answered, no evidence
	PullItem these = want(a0, PullMode::these);
	these.count = 2;
	these.pieces = { 1 };
	b.n->message(due + 2, pull_from({ these }, 1, 100));			// it had pieces of it
	CHECK(b.n->counts().shown_late == 0);
	b.n->message(due + 3, pull_from({ want(a0, PullMode::all) }, 1, 100));	// waited since before it was made
	CHECK(b.n->counts().shown_late == 1);	// pushed to node 1 alone, for two poll periods
	// the next all-reduce: node 4 pushes its partial sum to node 1 alone
	b.io.give_sums(*b.n, due + 4);
	b.fresh();
	b.n->message(due + 5, value_from(ValueName{ v_partial, 0, 1, 0 }, { 4, 1 }, 1));
	b.io.give_sums(*b.n, due + 6);
	b.fresh();
	b.n->partial_out(due + 7, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 1, { 5, 1, 1 });
	CHECK(b.n->counts().pushed_late == 1 && b.n->counts().pushed_late_all == 0);
	// its two pieces and their parity
	CHECK(b.io.sent().size() == 3 && b.io.sent()[0].first == 1 && b.io.sent()[2].first == 1 && b.io.sent()[0].second.h.type == MsgKind::value);
	// node 5 too: most of those that take it (nodes 1 and 5): to every one
	const ValueName a01{ v_partial, 1, 0, 0 };
	const uint64_t t5 = due + 8 + 2 * ms_ns(b.set.trip_ms);
	b.n->message(t5, pull_from({ want(a01, PullMode::all) }, 5, 1000));
	CHECK(b.n->counts().shown_late == 2);
	b.io.give_sums(*b.n, t5 + ns_per_ms);
	b.n->message(t5 + 2 * ns_per_ms, value_from(ValueName{ v_partial, 1, 1, 0 }, { 6, 1 }, 1));
	b.io.give_sums(*b.n, t5 + 3 * ns_per_ms);
	b.n->partial_out(t5 + 4 * ns_per_ms, b.n->assignment().load_epoch(), 1, c.kv_cache().version(), 0, 2, { 7, 1, 1 });
	const auto to_all = b.io.of_value(ValueName{ v_partial, 2, 0, 0 });
	std::string to;
	for (const auto &[x, m] : to_all)
		to += std::format(" {}:{}", x, (int)(m->h.part & 0xffff));
	CHECK(to_all.size() == 6 && b.n->counts().pushed_late_all == 1, std::format("to every one: two pieces and their parity each to nodes 1 and 5 (sent:{}; "
		 "pushed late to all {})", to, b.n->counts().pushed_late_all));
}

// A node shown late is pushed to till the time given (two poll periods after the pull that showed it: Pushing::pulled),
// and only if it takes the value; shown late again while it is pushed to, till the new time, not counted again
TEST(late_receivers_expire)
{
	LateReceivers l;
	CHECK(l.late(1, 0, 2 * S) && l.pushed_to({ 1, 5 }, 0) == std::vector<int>{ 1 } && l.pushed_to({ 5 }, 0).empty());
	CHECK(l.pushed_to({ 1 }, 2 * S - 1) == std::vector<int>{ 1 } && l.pushed_to({ 1 }, 2 * S).empty());
	CHECK(!l.late(1, S, 3 * S) && l.pushed_to({ 1 }, 2 * S) == std::vector<int>{ 1 } && l.pushed_to({ 1 }, 3 * S).empty());
	CHECK(l.late(1, 3 * S, 4 * S));
}

// A partial sum pushed to its stage within a tensor-parallel group (pushing_nodes.h): to its group's node of the
// stage's other shard, its pieces and their parity; in flight to it until it has left this node's link up (a pull is
// told so), given to any other node that pulls it. 2 stages of 2 shards, 8 nodes: node 4 (shard 0, stage 0). Node 0
// unable to progress: one group, nodes 4 and 1, node 5 a hot standby. With node 3 moved to shard 1 too and node 0 able:
// two groups by the layout, nodes 0 and 1, nodes 4 and 5 (shard 1's own nodes first), node 3 a hot standby.
TEST(push_to_stage)
{
	for (const bool three : { false, true }) {
		TestBed b(4);
		TestNode &n = *b.n;
		b.told(0, 0, three);
		if (three)
			b.told(3, 1, true);
		const NodeRequest &c = b.c();
		CHECK(c.computing().on() && c.computing().step() == 0);
		b.fresh();
		n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3, 1, 1 });
		const int to = three ? 5 : 1, standby = three ? 3 : 5;
		CHECK(b.io.sent().size() == 3);
		for (size_t i = 0; i < b.io.sent().size(); i++) {
			const auto &[x, m] = b.io.sent()[i];
			CHECK(x == to && m.h.src == 4);
			CHECK(i != 0 || m.data == (std::vector<char>{ 3, 1 }));
			CHECK(i != 1 || (m.data == std::vector<char>{ 1 } && m.h.part == (2u << 16 | 1)));
			CHECK(i != 2 || m.h.part == (2u << 16 | parity_index));
		}
		CHECK(n.counts().pushed == 1 && n.counts().pushed_bytes == 3);
		const ValueName a0{ v_partial, 0, 0, 0 };
		auto in_flight = [&](int x) {
			b.fresh();
			n.message(++b.t, pull_from({ want(a0, PullMode::all) }, x, 0));
			const std::vector<ValueName> s = said_to(b.io, x);
			return s.size() == 1 && s[0].kind == (v_partial | name_in_flight);
		};
		CHECK(in_flight(to) && !in_flight(standby));	// a hot standby: not pushed to, given
		CHECK(!in_flight(0));		// of its shard: not pushed to, given
		CHECK(b.io.sent().size() == 2 && b.io.sent()[0].first == 0 && b.io.sent()[0].second.h.type == MsgKind::value);
		CHECK(!in_flight(7));		// of stage 1
	}
}
