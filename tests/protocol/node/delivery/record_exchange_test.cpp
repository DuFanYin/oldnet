// Tests of the records exchanged between nodes (protocol/node/delivery/record_exchange.h).
#include <algorithm>
#include <cstring>
#include <optional>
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
	b.fresh();
	NodeRecord r;
	r.shard = 3;
	r.ready = true;
	r.version = 2u << 20;
	r.counter = 1;
	b.n->message(++b.t, record_msg(r, 7, rec_ready));	// node 7 ready on shard 3 (the same rank's, next stage)
	bool record = false, of = false;
	for (const auto &[x, m] : b.io.sent()) {
		CHECK(x == 7);
		record = record || (m.h.type == MsgKind::record && why_of(m) == rec_told);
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
			CHECK(who == (std::set<int>{ 0, 5 }));	// on shard 3's neighbours: every shard of stages 1 and 0
		}
	}
	CHECK(record && of);
	// node 1 itself, told that way of node 3 (on shard 3, a neighbour of shard 1) it did not have: tells it its record
	b.fresh();
	Msg a = passed_on_msg({ { 3, 3, true, 3u << 20 } }, 5);
	a.h.step = 1;
	b.n->message(++b.t, std::move(a));
	CHECK(b.io.sent().size() == 1 && b.io.sent()[0].first == 3 && why_of(b.io.sent()[0].second) == rec_told);
	b.fresh();
	Msg again = passed_on_msg({ { 3, 3, true, 3u << 20 } }, 5);	// had it: nothing
	again.h.step = 1;
	b.n->message(++b.t, std::move(again));
	CHECK(b.io.sent().empty());
	// loaded: rec_ready to its neighbours
	FakeIo io;
	TestNode n(b.layout, b.link, b.set, 2, io);
	n.start(1 * S, 1, b.layout.stores[2]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	CHECK(!io.sent().empty() && why_of(io.sent()[0].second) == rec_ready);
}

// The answers to a node made ready come at each answering node's turn, by its place among the ready node's shard's
// neighbours, ready_answers_a_tick / 2 nodes a tick: what comes to the ready node in a tick is bounded, however many
// neighbours it has. Node 40 of 80 (20 a shard, every shard next to every other): place 40, its turn the third tick
TEST(ready_answers_spread)
{
	Layout layout = ring_layout(2, 2, 80, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode n(layout, default_link, set, 40, io);
	n.start(1 * S, 1, layout.stores[40]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	const uint64_t tick = ms_ns(set.tick_ms);
	n.tick(2 * S);		// what it had to tell of itself, told
	io.settle();
	io.forget_sent();
	const uint64_t t = io.now + 1;
	auto answered = [&] {	// its records told node 7
		io.settle();
		int k = 0;
		for (const auto &[x, m] : io.sent())
			k += x == 7 && m.h.type == MsgKind::record && why_of(m) == rec_told;
		return k;
	};
	CHECK(40 / (ready_answers_a_tick / 2) == 2);
	NodeRecord r;
	r.shard = 3;
	r.ready = true;
	r.version = 2u << 20;
	r.counter = 1;
	n.message(t, record_msg(r, 7, rec_ready));
	n.tick(t + 2 * tick - 1);
	CHECK(answered() == 0);
	n.tick(t + 2 * tick);
	CHECK(answered() == 1);
	n.tick(t + 3 * tick);
	CHECK(answered() == 1);
}

// A node tells its neighbours its record on news of it (OwnRecord::news: where it is, and of each request its attempt,
// whether it can progress, is over, catches up, the stages it keeps), at the tick's end, and once more at the next poll
// period; not every poll period, nor as it does a step (how far it is is no news)
TEST(told_on_news)
{
	TestBed b(4, 2, { 70, 71, 72, 73 });	// node 4 on shard 0, with node 0
	TestNode &n = *b.n;
	const uint64_t p = ms_ns(b.set.poll_ms);
	auto told = [&] {	// records told node 0 since asked last
		b.settle();
		const size_t k = told_status(b.io, 0).size();
		b.io.forget_sent();
		return k;
	};
	n.tick(++b.t);		// what it had to tell, told, and once more at the next poll period
	n.tick(b.t += p);
	told();
	b.step_to(0);		// its first step: it keeps values of its stage now
	n.tick(++b.t);
	CHECK(told() == 1);
	n.tick(b.t += ms_ns(5));
	CHECK(told() == 0);
	n.tick(b.t += p);	// once more at the next poll period
	CHECK(told() == 1);
	n.tick(b.t += p);
	CHECK(told() == 0);
	b.step_to(3);		// three steps on: no news
	n.tick(++b.t);
	n.tick(b.t += p);
	CHECK(told() == 0 && b.c().kv_cache().done() == 3);
}

// A poll the coordinator asks a node to pass on (poll_forward: its shard's representative): the node answers it, and passes
// it on to the other nodes of its shard that are alive (poll_forwarded), with what the coordinator says of the request and
// where its shard's start is, without its own place or the nodes asked of. A node passed a poll takes it as the
// coordinator's word (here: the request over) and does not answer it
TEST(poll_passed_on)
{
	TestBed b;	// node 4 on shard 0, with node 0, told; its coordinator endpoint 8
	TestNode &n = *b.n;
	b.fresh();
	Msg m = make_msg(MsgKind::poll, 1, 0, 0, 0);
	m.h.src = 8;
	m.h.attempt = make_attempt(1, -1);
	encode(m, PollMsg{ 3, -1, -1, -1, false, true, false, PollData{ 2, 0, {}, { 5 }, { 1, 4, 5 } } });
	n.message(b.next(), std::move(m));
	b.settle();
	int answers = 0;
	std::optional<PollMsg> to0;
	for (const auto &[x, q] : b.io.sent()) {
		answers += x == 8 && q.h.type == MsgKind::record && why_of(q) == rec_poll;
		if (x == 0 && q.h.type == MsgKind::poll) {
			PollMsg f;
			CHECK(decode(q, f) && q.h.src == 4 && q.h.attempt == make_attempt(1, -1));
			to0 = f;
		}
	}
	CHECK(answers == 1 && to0 && to0->forwarded && !to0->forward && to0->number == 3 && to0->data.place == -1 && to0->data.about.empty() &&
	      to0->data.locations == (std::vector<int>{ 1, 4, 5 }));
	b.fresh();
	Msg f = make_msg(MsgKind::poll, 1, 0, 0, 0);
	f.h.src = 0;
	f.h.attempt = make_attempt(1, -1);
	encode(f, PollMsg{ 4, -1, -1, -1, true, false, true, PollData{} });
	n.message(b.next(), std::move(f));
	b.settle();
	CHECK(b.c().over());
	for (const auto &[x, q] : b.io.sent())
		CHECK(!(q.h.type == MsgKind::record && why_of(q) == rec_poll));
}

// The end of a request (Drop) is told on in the records: a node that its coordinator did not reach learns it from another
// node's, and says so in its own (nothing else of it)
TEST(over_told)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);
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
	TestNode n(layout, default_link, set, 2, io);
	n.start(1 * S, 1, layout.stores[2]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	auto poll = [&](uint64_t t, const std::vector<int> &about) {
		Msg m = make_msg(MsgKind::poll, 1, 0, -1, 0);
		m.h.src = 8;
		m.h.step = 5;
		m.h.attempt = make_attempt(1, -1);
		if (!about.empty())
			encode(m, PollMsg{ 5, -1, 0, -1, false, false, false, PollData{ -1, 0, {}, about, {} } });
		io.forget_sent();
		n.message(t, std::move(m));
		NodeRecord r;
		std::vector<ValueName> names;
		int answers = 0;
		for (const auto &[to, a] : io.sent())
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
