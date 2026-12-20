// Tests of the shard a node serves (protocol/node/assignment/assignment.h): leaving it only for a node farther on, a shard that could not be loaded or computed.
#include "tests/protocol/harness.h"

using namespace protocol;

// Assign, the node's side: a node with a KV cache that can progress leaves its shard only for a node that is farther on than it is
// now: a later attempt; in the same attempt more steps done; as many and a lower number.
TEST(leaves_for_farther)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(layout, default_link, set, 4, io, io, io, io);	// home shard 0
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(20, 5);
	Msg r = request_msg(q, make_attempt(2, -1), 8);
	n.message(2 * S, std::move(r));
	CHECK(n.assignment().ready() && n.assignment().shard() == 0 && n.requests().at(1).request.kv_cache().held() && n.requests().at(1).request.kv_cache().done() == -1 && n.requests().at(1).request.attempt() == make_attempt(2, -1));
	uint64_t t = 3 * S;
	auto assign_ = [&](std::vector<NodeProgress> keep) {
		Msg a = assign_msg(1, n.assignment().version(), 8, keep);
		n.message(++t, std::move(a));
	};
	assign_({});				// nobody is said to stay
	CHECK(n.assignment().shard() == 0 && n.counts().refused == 1);
	assign_({ { 1, 7, make_attempt(2, -1), -1 } });		// as far, a higher number
	CHECK(n.assignment().shard() == 0 && n.counts().refused == 2);
	assign_({ { 1, 0, make_attempt(1, -1), 30 } });		// an earlier attempt
	CHECK(n.assignment().shard() == 0 && n.counts().refused == 3);
	assign_({ { 1, 4, make_attempt(2, -1), 30 } });		// itself
	CHECK(n.assignment().shard() == 0 && n.counts().refused == 4);
	assign_({ { 7, 0, make_attempt(2, -1), 30 } });		// another request's
	CHECK(n.assignment().shard() == 0 && n.counts().refused == 5);
	assign_({ { 1, 7, make_attempt(2, -1), 0 } });		// farther on
	CHECK(n.assignment().shard() == 1 && n.counts().refused == 5 && !n.requests().at(1).request.kv_cache().held());
	// as far and a lower number; a later attempt
	for (const NodeProgress &k : { NodeProgress{ 1, 0, make_attempt(2, -1), -1 }, NodeProgress{ 1, 7, make_attempt(3, -1), no_step + 1 } }) {
		FakeIo io2;
		Node m(layout, default_link, set, 4, io2, io2, io2, io2);
		m.start(1 * S, 1, layout.stores[4]);
		m.loaded(1 * S + 1, m.assignment().load_epoch(), true);
		Msg r2 = request_msg(q, make_attempt(2, -1), 8);
		m.message(2 * S, std::move(r2));
		Msg a = assign_msg(1, m.assignment().version(), 8, { k });
		m.message(3 * S, std::move(a));
		CHECK(m.assignment().shard() == 1 && m.counts().refused == 0);
	}
}

// Assign's one order (farther, msg.h), the coordinator's side and the node's on the same records: of a shard's nodes with a
// KV cache that can progress the coordinator keeps the one farthest on and may move the others (Assignments::movable); each node it
// moves takes the assignment, and the one it keeps takes none that names another of them as the one that stays.
// Shard 0's four nodes, their KV caches at every way of steps -1, 0 and 1 of one attempt.
TEST(farther_alike)
{
	Layout layout = ring_layout(2, 2, 16, 2);
	Settings set = settings_for_tests();
	const std::vector<int> on = { 0, 4, 8, 12 };	// shard 0's nodes
	const uint64_t attempt = make_attempt(2, -1);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(20, 5);
	for (int code = 0; code < 81; code++) {
		std::map<int, int32_t> done;		// by node: its last step done
		for (int i = 0, k = code; i < 4; i++, k /= 3)
			done[on[i]] = k % 3 - 1;
		// the coordinator's: its view, and the picture it makes
		NodeView nodes(layout, set, 1);
		Assignments as(layout, set);
		std::map<int, ViewEntry> answers;
		View fresh(nodes, 0);
		for (int n : on) {
			answers[n].record.shard = 0;
			answers[n].record.ready = true;
			answers[n].record.requests = { RequestStatus{ 1, attempt, done[n], true } };
			fresh.add(n, answers[n]);
		}
		const ShardSummary pic(layout, 1, attempt, fresh);	// shard 0's four nodes ready, each with a KV cache that can progress
		const std::vector<Assignments::Move> moves = as.movable(1, pic);
		CHECK(moves.size() == 3);
		int must_stay = -1;
		for (int n : on)
			if (std::none_of(moves.begin(), moves.end(), [n](const Assignments::Move &mv) { return mv.node == n; }))
				must_stay = n;
		// a node of shard 0, ready, with request 1's KV cache where its record said
		auto as_said = [&](Node &x) {
			x.start(1 * S, 1, layout.stores[x.id]);
			x.loaded(1 * S + 1, x.assignment().load_epoch(), true);
			x.message(2 * S, request_msg(q, attempt, layout.N));
			if (done[x.id] >= 0)	// another node of shard 0 gives it its KV cache after that step
				x.message(2 * S + 1, kv_cache_from(x.id == on[0] ? on[1] : on[0], 0, attempt, done[x.id], Snapshot{ 1, 7, 20 + done[x.id], {} }));
			CHECK(x.requests().at(1).request.kv_cache().done() == done[x.id]);
		};
		for (const Assignments::Move &mv : moves) {
			FakeIo io;
			Node x(layout, default_link, set, mv.node, io, io, io, io);
			as_said(x);
			x.message(3 * S, assign_msg(1, x.assignment().version(), layout.N, mv.farthest));
			CHECK(x.assignment().shard() == 1);
		}
		FakeIo io;
		Node x(layout, default_link, set, must_stay, io, io, io, io);
		as_said(x);
		for (int n : on)
			if (n != must_stay) {
				x.message(3 * S + n, assign_msg(1, x.assignment().version(), layout.N, { NodeProgress{ 1, n, attempt, done[n] } }));
				CHECK(x.assignment().shard() == 0);
			}
	}
}

// Stay on one shard: a shard that could not be loaded sends the node back to its home shard, to load its own; an answer
// of a read since replaced does nothing
TEST(load_failed)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(layout, default_link, set, 4, io, io, io, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Msg a = assign_msg(2, n.assignment().version(), 8, {});
	a.h.pos = 2;			// fetched from node 2
	n.message(2 * S, std::move(a));
	CHECK(n.assignment().shard() == 2 && !n.assignment().ready() && io.loads == 2);
	const uint32_t load_epoch = n.assignment().load_epoch();
	n.loaded(3 * S, load_epoch, false);
	CHECK(n.assignment().shard() == 0 && !n.assignment().ready() && io.loads == 3 && n.assignment().load_epoch() != load_epoch && io.logged("could not load shard 2"));
	n.loaded(4 * S, load_epoch, true);	// the read replaced
	CHECK(!n.assignment().ready());
	n.loaded(5 * S, n.assignment().load_epoch(), true);
	CHECK(n.assignment().ready() && n.assignment().shard() == 0);
	n.loaded(6 * S, n.assignment().load_epoch(), false);	// on its home shard: it stays
	CHECK(n.assignment().shard() == 0 && io.loads == 3);
}

// Stay on one shard: a node whose home shard could not be loaded (its memory empty) stays on it, and loads it again
// after a while; then again, while it cannot
TEST(home_load_failed)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(layout, default_link, set, 4, io, io, io, io);	// home shard 0
	n.start(1 * S, 1, layout.stores[4]);
	CHECK(io.loads == 1);
	n.loaded(2 * S, n.assignment().load_epoch(), false);
	CHECK(n.assignment().shard() == 0 && !n.assignment().ready() && io.loads == 1 && io.logged("could not load shard 0"));
	uint64_t t = 2 * S;
	for (; t < 12 * S && io.loads == 1; t += n.tick_ns())
		n.tick(t);
	const uint64_t retry = ms_ns(set.load_retry_ms);	// the tick after load_retry_ms, then one more
	CHECK(io.loads == 2 && t > 2 * S + retry && t <= 2 * S + retry + 2 * n.tick_ns() && io.logged("loads shard 0 again"));
	CHECK(n.assignment().shard() == 0 && !n.assignment().ready());
	n.loaded(t, n.assignment().load_epoch(), false);
	for (const uint64_t from = t; t < from + 10 * S && io.loads == 2; t += n.tick_ns())
		n.tick(t);
	CHECK(io.loads == 3 && n.assignment().shard() == 0 && !n.assignment().ready());
	n.loaded(t, n.assignment().load_epoch(), true);
	CHECK(n.assignment().ready() && n.assignment().shard() == 0);
	for (const uint64_t from = t; t < from + 20 * S; t += n.tick_ns())
		n.tick(t);
	CHECK(io.loads == 3);
	// assigned to another shard meanwhile: it loads that one, not its home shard again
	FakeIo io2;
	Node m(layout, default_link, set, 4, io2, io2, io2, io2);
	m.start(1 * S, 1, layout.stores[4]);
	m.loaded(2 * S, m.assignment().load_epoch(), false);
	m.message(3 * S, assign_msg(1, m.assignment().version(), 8, {}));
	CHECK(m.assignment().shard() == 1 && io2.loads == 2);
	for (t = 3 * S; t < 20 * S; t += m.tick_ns())
		m.tick(t);
	CHECK(m.assignment().shard() == 1 && io2.loads == 2);
}

// A node on another shard, ready, told that the shard cannot be computed there after all (a shard of stage 0 whose
// rows of the tables none of the nodes that hold them gave: runtime/node/rows.h): back to its home shard, as when its
// load failed; the coordinator, seeing the shard without it, assigns another
TEST(cannot_compute)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(layout, default_link, set, 4, io, io, io, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	n.message(2 * S, assign_msg(1, n.assignment().version(), 8, {}));
	n.loaded(3 * S, n.assignment().load_epoch(), true);
	CHECK(n.assignment().shard() == 1 && n.assignment().ready() && io.loads == 2);
	const uint64_t v = n.assignment().version();
	const uint32_t e = n.assignment().load_epoch();
	n.loaded(4 * S, e, false);
	CHECK(n.assignment().shard() == 0 && !n.assignment().ready() && io.loads == 3 && n.assignment().version() > v && n.assignment().load_epoch() != e);
	CHECK(io.logged("could not load shard 1 (it cannot be computed here)"));
	n.loaded(5 * S, e, false);	// another request's step said so too: of the load before, dropped
	CHECK(n.assignment().shard() == 0 && io.loads == 3);
}
