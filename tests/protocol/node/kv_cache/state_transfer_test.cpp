// Tests of a whole state from a node of the shard (protocol/node/kv_cache/state_transfer.h).
#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

// State transfer's second hint: a node that has waited a poll period while a node of its shard is
// farther on asks for that node's state and takes it; its own state stays usable all along.
void test_takes_farther_state()
{
	Layout lay = ring_layout(3, 2, 12, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(lay, default_link, set, 8, io, io);	// shard 2 (stage 1 of three), with node 2
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	Msg rq = request_msg(q, make_attempt(1, -1), 12);
	n.message(2 * S, std::move(rq));
	const NodeRequest &c = n.requests().at(1);
	CHECK(c.state.held() && c.state.done() == -1 && usable(n, c));	// it waits for stage 0's hidden state of step 0
	uint32_t counter = 0;
	auto told = [&](uint64_t t, int32_t done) {
		NodeRecord r;
		r.shard = 2;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, make_attempt(1, -1), done, true } };
		Msg m = record_msg(r, 2);
		n.message(t, std::move(m));
	};
	auto asked = [&]() {
		int k = 0;
		for (const auto &[to, m] : io.out)
			k += m.h.type == K_STATE_REQ && to == 2;
		io.out.clear();
		return k;
	};
	n.tick(2 * S + 50 * MS);		// from here it waits
	told(2 * S + 100 * MS, 3);		// node 2 has done step 3, and this node has not waited long
	n.tick(2 * S + 900 * MS);
	CHECK(asked() == 0 && !StateTransfer::lags(c, n.membership().facts()));
	told(3 * S + 100 * MS, -1);		// it has waited a poll period, and node 2 is only as far
	n.tick(3 * S + 200 * MS);
	CHECK(asked() == 0 && !StateTransfer::lags(c, n.membership().facts()));
	told(3 * S + 300 * MS, 3);
	n.tick(3 * S + 400 * MS);
	CHECK(asked() == 1 && StateTransfer::lags(c, n.membership().facts()) && usable(n, c));
	n.message(3 * S + 500 * MS, state_from(2, 2, make_attempt(1, -1), 3, Snapshot{ 1, 7, 0, {} }));
	CHECK(io.restores == 1 && c.state.done() == 3 && usable(n, c) && io.logged("one less far"));
	CHECK(!io.logged("WRONG"));
}

// A node that takes a whole state begins to catch up and tells its neighbours its record at once, which says what it
// holds once the state is in place: the state at that step, usable (it was at a dead end, and is no longer), catching
// up, no state coming; and the other node of its shard pushes in its place. Node 4 (shard 4, the last stage of three,
// with node 10), at a dead end, takes node 10's state after step 3.
void test_record_after_state()
{
	Layout lay = ring_layout(3, 2, 12, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	CHECK(n.membership().shard() == 4 && lay.last_stage(4));
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 12));
	NodeRecord r;
	r.shard = 4;
	r.ready = true;
	r.version = 1u << 20;
	r.counter = 1;
	r.requests = { RequestStatus{ 1, make_attempt(1, -1), -1, true } };
	n.message(2 * S + 1, record_msg(r, 10));	// node 10, level with it: this node, the lower-numbered, pushes
	NodeRequest &c = ProtocolTest::requests(n).at(1);
	CHECK(pushes_by_record(n, c) && !pushes_by_record(n, c, 10, false));
	ProtocolTest::stuck(c.wait) = true;	// at a dead end: it would take a whole state now
	CHECK(c.state.held() && !usable(n, c));
	io.out.clear();
	n.message(3 * S, state_from(10, 4, make_attempt(1, -1), 3, Snapshot{ 1, 7, 4, {} }));
	CHECK(io.restores == 1 && c.state.done() == 3 && usable(n, c) && io.logged("one it could not go on from"));
	CHECK(!pushes_by_record(n, c) && pushes_by_record(n, c, 10, false));
	const std::vector<RequestStatus> told = told_status(io, 10);
	CHECK(told.size() == 1 && n.counts().catch_ups == 1);
	CHECK(told[0].done == 3 && told[0].usable && told[0].catching);
}
