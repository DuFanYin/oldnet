// Tests of the records exchanged between nodes (protocol/node/delivery/record_exchange.h).
#include <algorithm>
#include <cstring>
#include <set>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace protocol;

// A node made ready tells its neighbours that it is (rec_ready); each answers at once with its record and the
// records it has of the nodes on the ready node's neighbouring shards (rec_of, step 1); the ready node tells its
// record to those it did not have
TEST(ready_asks)
{
	TestBed b(1);	// node 1, shard 1: told nodes 0 and 5
	b.link.datagram_max = 1200;
	b.io.out.clear();
	NodeRecord r;
	r.shard = 3;
	r.ready = true;
	r.version = 2u << 20;
	r.counter = 1;
	b.n->message(++b.t, record_msg(r, 7, rec_ready));	// node 7 ready on shard 3 (the same rank's, next stage)
	bool record = false, of = false;
	for (const auto &[x, m] : b.io.out) {
		CHECK(x == 7);
		record = record || (m.h.type == MsgKind::record && why_of(m) == rec_periodic);
		if (m.h.type == MsgKind::record && why_of(m) == rec_of) {
			of = m.h.step == 1;
			WireReader rd(m.data);
			const int32_t k = rd.get<int32_t>();
			std::set<int> who;
			for (int i = 0; i < k; i++) {
				who.insert(rd.get<int32_t>());
				rd.get<int32_t>();
				rd.get<uint32_t>();
				rd.get<uint64_t>();
			}
			CHECK(who == std::set<int>{ 5 });	// on shard 3's neighbours: stage 1's shards, rank 1's of stage 0
		}
	}
	CHECK(record && of);
	// node 1 itself, told that way of node 3 (on shard 3, a neighbour of shard 1) it did not have: tells it its record
	b.io.out.clear();
	Msg a = passed_on_msg({ { 3, 3, true, 3u << 20 } }, 5);
	a.h.step = 1;
	b.n->message(++b.t, std::move(a));
	CHECK(b.io.out.size() == 1 && b.io.out[0].first == 3 && why_of(b.io.out[0].second) == rec_periodic);
	b.io.out.clear();
	Msg again = passed_on_msg({ { 3, 3, true, 3u << 20 } }, 5);	// had it: nothing
	again.h.step = 1;
	b.n->message(++b.t, std::move(again));
	CHECK(b.io.out.empty());
	// loaded: rec_ready to its neighbours
	FakeIo io;
	Node n(b.layout, b.link, b.set, 2, io, io, io, io);
	n.start(1 * S, 1, b.layout.stores[2]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	CHECK(!io.out.empty() && why_of(io.out[0].second) == rec_ready);
}

// The end of a request (Drop) is told on in the records: a node that its coordinator did not reach learns it from another
// node's, and says so in its own (nothing else of it)
TEST(over_told)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(layout, default_link, set, 4, io, io, io, io);
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Request r;
	r.n_gen = 4;
	r.prompt.assign(20, 5);
	n.message(2 * S, request_msg(r, make_attempt(1, -1), 2 * layout.N));
	CHECK(n.requests().count(1) && !n.requests().at(1).request.over());
	NodeRecord x;
	x.shard = 1;
	x.ready = true;
	x.version = 1ull << 32;
	x.counter = 1;
	RequestStatus st;
	st.request_id = 1;
	st.attempt = make_attempt(1, -1);
	st.over = true;
	x.requests = { st };
	n.message(3 * S, record_msg(x, 1));
	CHECK(n.requests().at(1).request.over() && io.logged("request 1 is over: its coordinator has every token (node 1 says so)"));
	const NodeRecord mine = n.own_record().record(false);
	CHECK(mine.requests.size() == 1 && mine.requests[0].request_id == 1 && mine.requests[0].over && mine.requests[0].done == no_step &&
	      !mine.requests[0].can_progress);
	NodeRecord back;
	std::vector<ValueName> ns;
	CHECK(read_record(record_msg(mine, 0), back, ns) && back.requests.size() == 1 && back.requests[0].over);
}

// ask_neighbours, a node's side: a coordinator's poll that asks of nodes has the answer tell of each when this node last
// heard from it (directly or through others) and its record as the directory has it, with its part of the polled
// request; of one never heard from, -1 and no part; not of the node itself, nor of one that is no node
TEST(heard_of)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(layout, default_link, set, 2, io, io, io, io);
	n.start(1 * S, 1, layout.stores[2]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	auto poll = [&](uint64_t t, const std::vector<int> &about) {
		Msg m = make_msg(MsgKind::poll, 1, 0, -1, 0);
		m.h.src = 8;
		m.h.step = 5;
		m.h.attempt = make_attempt(1, -1);
		if (!about.empty())
			encode(m, PollMsg{ 5, -1, 0, -1, false, PollData{ -1, 0, {}, about, {} } });
		io.out.clear();
		n.message(t, std::move(m));
		NodeRecord r;
		std::vector<ValueName> names;
		int answers = 0;
		for (const auto &[to, a] : io.out)
			if (to == 8 && a.h.type == MsgKind::record && (a.h.flags & ~heard_flag) == rec_poll && a.h.step == 5) {
				CHECK(read_record(a, r, names));
				answers++;
			}
		CHECK(answers == 1);
		return r;
	};
	CHECK(poll(2 * S, {}).heard.empty());	// the request is known from now on
	NodeRecord r3;
	r3.shard = 3;
	r3.ready = true;
	r3.version = (uint64_t)3 << 32 | 2;
	r3.counter = 7;
	r3.requests = { RequestStatus{ 1, make_attempt(1, -1), 4, true } };
	n.message(2 * S + 100 * ns_per_ms, record_msg(r3, 3));
	const NodeRecord r = poll(2 * S + 400 * ns_per_ms, { 3, 5, 2, 99, -1 });
	CHECK(r.heard.size() == 2);
	const NeighbourReport &h = r.heard[0];
	CHECK(h.node == 3 && h.ago_ms == 300 && h.shard == 3 && h.ready && h.version == r3.version && h.counter == 7);
	CHECK(h.has_said && h.said.attempt == make_attempt(1, -1) && h.said.done == 4 && h.said.can_progress);
	CHECK(r.heard[1].node == 5 && r.heard[1].ago_ms == -1 && r.heard[1].version == 0 && !r.heard[1].has_said);
	// a node that has not run for two poll periods (its last tick at 3 s, then nothing until 10 s) handles what waited
	// for it as if it had just come: for failure_timeout_ms it says it heard from nobody, then again how long ago it did
	n.tick(3 * S);
	n.message(10 * S, record_msg(r3, 3));
	CHECK(poll(10 * S + 400 * ns_per_ms, { 3 }).heard.at(0).ago_ms == -1);
	for (int t = 11; t <= 14; t++)
		n.tick(t * S);
	CHECK(poll(14 * S, { 3 }).heard.at(0).ago_ms == -1);	// 4 s after: not yet
	n.message(14 * S + 100 * ns_per_ms, record_msg(r3, 3));
	CHECK(poll(14 * S + 400 * ns_per_ms, { 3 }).heard.at(0).ago_ms == 300);
}
