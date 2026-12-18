// Tests of pushing what a node made (protocol/node/delivery/pushing.h): in turn, to the late, across racks.
#include <cstring>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace protocol;

// What a stage hands on, pushed in pieces to two nodes of the next stage: the first piece to each first, saying when
// all of it to that node will have left this node's link up (its parity after both nodes' rest: to the second,
// later); then the rest to each in turn; then their parity to each. A node that has such a piece takes
// the rest as in flight until then: it is not pulled before that time and missing_timeout_ms more, though the missing timeout passed,
// and is after.
TEST(push_in_turn)
{
	const uint64_t q = 20 * ns_per_ms;
	{
		TestBed b;	// node 4 pushes what shard 0 hands on (the highest-numbered of nodes 0 and 4)
		b.link.mbit = 1;	// a piece's time on the link: about half a millisecond
		b.told(2, 2, true);
		b.told(6, 2, true);
		const NodeRequest &c = b.c();
		b.io.out.clear();
		StepResult d;
		d.hidden = { 1, 2, 3 };
		b.n->done(++b.t, b.n->assignment().load_epoch(), 1, c.kv_cache.version(), 0, std::move(d));
		std::vector<std::pair<int, Msg>> v;
		for (const auto &[x, m] : b.io.out)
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
				pieces += b.link.ns(m.data.size());
		CHECK((uint64_t)(v[0].second.h.aux - 1) * ns_per_ms >= pieces);
		CHECK((v[0].second.h.flags & in_turn_flag) && (v[1].second.h.flags & in_turn_flag) && !(v[2].second.h.flags & in_turn_flag));
		for (uint32_t i = 1; i < k; i++)
			CHECK(v[1 + i].first == 2 && v[1 + i].second.h.part == (k << 16 | i) && v[k + i].first == 6 && v[k + i].second.h.part == (k << 16 | i));
	}
	{	// node 6 (shard 2, stage 1) waits for stage 0's step 0: its first piece, the rest in flight for 50 ms more
		TestBed b(6);
		const NodeRequest &c = b.c();
		const ValueName h{ v_hidden, 0, 0, 0 };
		CHECK(!c.computing.on() && std::count(c.wait.values().begin(), c.wait.values().end(), h) == 1);
		std::vector<Msg> vs = datagrams(value_from(h, { 1, 2, 3, 4, 5, 6 }, 4), 2);
		vs[0].h.aux = 51;
		vs[0].h.flags |= in_turn_flag;
		b.io.out.clear();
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

// Pushing to the late by its evidence's reach: a node that does not push shard 0's partial sums (node 4: node 0 does),
// pulled whole a partial sum it made long before by node 1 that waited since before then, pushes to node 1 alone for
// two poll periods; to every node that takes them (a multicast) once most of them did so. A pull by a node that began
// to wait after the value should have come, by piece, or a question about a value larger than a datagram, is no
// evidence.
TEST(pushing_to_the_late_reach)
{
	TestBed b;
	b.told(0, 0, true);
	const NodeRequest &c = b.c();
	const ValueName a0{ v_partial, 0, 0, 0 };
	b.n->partial_out(++b.t, b.n->assignment().load_epoch(), 1, c.kv_cache.version(), 0, 0, { 3, 1, 1 });
	const uint64_t born = b.t;
	CHECK(b.io.mc.empty() && !pushes_by_record(*b.n, c));
	const uint64_t due = born + ms_ns(b.set.trip_ms) + 1 * ns_per_ms;
	b.n->message(due, pull_from({ want(a0, PullMode::all) }, 1, 0));		// began to wait later
	b.n->message(due + 1, pull_from({ want(a0, PullMode::ask) }, 1, 100));	// a question: answered, no evidence
	PullItem these = want(a0, PullMode::these);
	these.count = 2;
	these.pieces = { 1 };
	b.n->message(due + 2, pull_from({ these }, 1, 100));			// it had pieces of it
	CHECK(b.n->counts().shown_late == 0 && c.late.pushed_to({ 1, 5 }, due + 2).empty());
	b.n->message(due + 3, pull_from({ want(a0, PullMode::all) }, 1, 100));	// waited since before it was made
	// pushed to node 1 alone, for two poll periods
	CHECK(b.n->counts().shown_late == 1 && c.late.pushed_to({ 1, 5 }, due + 3) == std::vector<int>{ 1 });
	CHECK(c.late.pushed_to({ 1 }, due + 3 + 2 * S - 1) == std::vector<int>{ 1 } && c.late.pushed_to({ 1 }, due + 3 + 2 * S).empty());
	// the next all-reduce: node 4 pushes its partial sum to node 1 alone
	b.io.give_sums(*b.n, due + 4);
	b.io.out.clear();
	b.n->message(due + 5, value_from(ValueName{ v_partial, 0, 1, 0 }, { 4, 1 }, 1));
	b.io.give_sums(*b.n, due + 6);
	b.io.out.clear();
	b.n->partial_out(due + 7, b.n->assignment().load_epoch(), 1, c.kv_cache.version(), 0, 1, { 5, 1, 1 });
	CHECK(b.io.mc.empty() && b.n->counts().pushed_late == 1 && b.n->counts().pushed_late_all == 0);
	// its two pieces, no parity: node 0 pushes it to node 1 too (with_parity)
	CHECK(b.io.out.size() == 2 && b.io.out[0].first == 1 && b.io.out[1].first == 1 && b.io.out[0].second.h.type == MsgKind::value);
	// node 5 too: most of those that take it (nodes 1 and 5): multicast, as the pushing node's
	const ValueName a01{ v_partial, 1, 0, 0 };
	b.n->message(due + 8 + 2 * ms_ns(b.set.trip_ms), pull_from({ want(a01, PullMode::all) }, 5, 1000));
	CHECK(b.n->counts().shown_late == 2);
	b.io.give_sums(*b.n, due + 9 * S / 1000);
	b.n->message(due + 10 * S / 1000, value_from(ValueName{ v_partial, 1, 1, 0 }, { 6, 1 }, 1));
	b.io.give_sums(*b.n, due + 11 * S / 1000);
	b.n->partial_out(due + 12 * S / 1000, b.n->assignment().load_epoch(), 1, c.kv_cache.version(), 0, 2, { 7, 1, 1 });
	CHECK(b.io.mc.size() == 2 && b.n->counts().pushed_late_all == 1);
}

// A multicast reaches one rack (pushing.cpp): a partial sum is multicast only when a node of the stage is in the
// sender's rack, and the same pieces go to each node of the stage in another that the shard has no pushing node in; a
// multicast still in flight is said to be coming only to the nodes of the stage in the sender's rack. 2 stages of 2
// shards, 8 nodes: node 4 (shard 0, stage 0) in rack 1 with stage 1's nodes, stage 0's others in rack 0;
// node 0 told unable to progress, so that node 4 pushes shard 0's partial sums.
TEST(push_across_racks)
{
	for (const bool three : { false, true }) {	// node 3 (rack 1) on shard 1 too
		TestBed b(4, { 0, 0, 1, 1, 1, 0, 1, 1 });
		Node &n = *b.n;
		CHECK(b.layout.several_racks());
		b.told(0, 0, false);
		if (three)
			b.told(3, 1, true);
		const NodeRequest &c = b.c();
		CHECK(c.computing.on() && c.computing.step() == 0);
		b.io.out.clear();
		n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache.version(), 0, 0, { 3, 1, 1 });
		// without node 3 no node of the stage is in this node's rack: not multicast
		CHECK(b.io.mc.size() == (three ? 3u : 0u));	// its two pieces and their parity
		CHECK(b.io.out.size() == 6 && b.io.out[0].first == 1 && b.io.out[1].first == 1 && b.io.out[2].first == 1 &&
		      b.io.out[3].first == 5 && b.io.out[4].first == 5 && b.io.out[5].first == 5);
		CHECK(b.io.out[0].second.data == (std::vector<char>{ 3, 1 }) && b.io.out[1].second.data == std::vector<char>{ 1 } &&
		      b.io.out[2].second.h.part == (2u << 16 | parity_index));
		CHECK(b.io.out[1].second.h.part == (2u << 16 | 1) && b.io.out[3].second.h.src == 4);
		CHECK(n.counts().pushed == (three ? 3u : 2u) && n.counts().pushed_bytes == (three ? 9u : 6u));
		CHECK(n.counts().pushed_away == 2 && n.counts().pushed_away_bytes == 6);
		const ValueName a0{ v_partial, 0, 0, 0 };
		auto in_flight = [&](int x) {
			b.io.out.clear();
			n.message(++b.t, pull_from({ want(a0, PullMode::all) }, x, 0));
			const std::vector<ValueName> s = said_to(b.io, x);
			return s.size() == 1 && s[0].kind == (v_partial | name_in_flight);
		};
		CHECK(in_flight(5));		// its copy is in flight
		CHECK(!in_flight(0));		// rack 0: neither a copy nor the multicast: given
		CHECK(b.io.out.size() == 2 && b.io.out[0].first == 0 && b.io.out[0].second.h.type == MsgKind::value);
		CHECK(in_flight(3) == three);	// rack 1, on the stage: the multicast (when there was one) in flight
		CHECK(!in_flight(7));		// rack 1, of stage 1: the multicast to stage 0 does not reach it
	}
}
