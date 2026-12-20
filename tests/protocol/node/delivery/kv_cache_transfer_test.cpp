// Tests of a KV cache from a node of the shard (protocol/node/delivery/kv_cache_transfer.h).
#include "tests/protocol/harness.h"

using namespace protocol;

// KV cache transfer's second hint: a node that waits, its KV cache gone on by no step for a poll period, while a node
// of its shard is farther on asks for that node's KV cache and takes it; its own KV cache stays able to progress all
// along.
TEST(takes_farther_kv_cache)
{
	Layout layout = ring_layout(3, 2, 12, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(layout, default_link, set, 8, io, io, io, io);	// shard 2 (stage 1 of three), with node 2
	n.start(1 * S, 1, layout.stores[8]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	Msg rq = request_msg(q, make_attempt(1, -1), 12);
	n.message(2 * S, std::move(rq));
	const NodeRequest &c = n.requests().at(1).request;
	CHECK(c.kv_cache().held() && c.kv_cache().done() == -1 && can_progress(n, c));	// it waits for stage 0's hidden state of step 0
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
			k += m.h.type == MsgKind::kv_cache_ask && to == 2;
		io.out.clear();
		return k;
	};
	n.tick(2 * S + 50 * ns_per_ms);		// from here it waits
	told(2 * S + 100 * ns_per_ms, 3);		// node 2 has done step 3, and this node has not waited long
	n.tick(2 * S + 900 * ns_per_ms);
	CHECK(asked() == 0 && !n.policies().catch_up_due(c));
	told(3 * S + 100 * ns_per_ms, -1);		// it has waited a poll period, and node 2 is only as far
	n.tick(3 * S + 200 * ns_per_ms);
	CHECK(asked() == 0 && !n.policies().catch_up_due(c));
	told(3 * S + 300 * ns_per_ms, 3);
	n.tick(3 * S + 400 * ns_per_ms);
	CHECK(asked() == 1 && n.policies().catch_up_due(c) && can_progress(n, c));
	n.message(3 * S + 500 * ns_per_ms, kv_cache_from(2, 2, make_attempt(1, -1), 3, Snapshot{ 1, 7, 0, {} }));
	CHECK(io.restores == 1 && c.kv_cache().done() == 3 && can_progress(n, c) && io.logged("one less far"));
	CHECK(!io.logged("WRONG"));
}

// The hint counts from when the KV cache last went on (it was taken, or did a step), not from when the wait began:
// what it waits for changes as some of it comes (here one of stage 0's partial sums of the handoff of step 0; on a stage
// before the last, the head's input of each step), and the wait begins again each time, while its KV cache stays where
// it was. Node 8 (shard 2, stage 1 of three, with node 2) holds the empty KV cache from 2 s.
TEST(catch_up_by_kv_cache)
{
	Layout layout = ring_layout(3, 2, 12, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(layout, default_link, set, 8, io, io, io, io);
	n.start(1 * S, 1, layout.stores[8]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 12));
	const NodeRequest &c = n.requests().at(1).request;
	n.tick(2 * S + 50 * ns_per_ms);
	const ValueName h{ v_partial, handoff_allreduce, 0, 0 };
	const uint64_t held_from = c.kv_cache().went_on_at();
	CHECK(c.kv_cache().held() && c.kv_cache().done() == -1 && held_from > 0 && held_from <= 2 * S + 50 * ns_per_ms && c.wait().waits_for(h));
	NodeRecord r;
	r.shard = 2;
	r.ready = true;
	r.version = 1u << 20;
	r.counter = 1;
	r.requests = { RequestStatus{ 1, make_attempt(1, -1), 3, true } };
	n.message(2 * S + 100 * ns_per_ms, record_msg(r, 2));	// node 2 has done step 3
	n.message(2 * S + 600 * ns_per_ms, handoff_from(0, 0, 0, 1, 0));	// shard 0's partial sum of the handoff: the wait begins again
	n.tick(2 * S + 600 * ns_per_ms);
	CHECK(!c.wait().waits_for(h) && !c.wait().values().empty() && c.wait().began() >= 2 * S + 600 * ns_per_ms && c.kv_cache().went_on_at() == held_from);
	io.out.clear();
	n.tick(held_from + ms_ns(set.poll_ms) - 1);
	CHECK(!n.policies().catch_up_due(c));
	n.tick(held_from + ms_ns(set.poll_ms));
	int asked = 0;
	for (const auto &[to, m] : io.out)
		asked += m.h.type == MsgKind::kv_cache_ask && to == 2;
	CHECK(n.policies().catch_up_due(c) && asked == 1 && can_progress(n, c));
	CHECK(!io.logged("WRONG"));
}

// A node that takes a KV cache begins to catch up and tells its neighbours its record at once, which says what it
// holds once the KV cache is in place: the KV cache at that step, able to progress (it waited at a lost value, and does no longer), catching
// up, no KV cache coming; and the other node of its shard pushes in its place. Node 4 (shard 4, the last stage of three,
// with node 10), at a lost value, takes node 10's KV cache after step 3.
TEST(record_after_kv_cache)
{
	Layout layout = ring_layout(3, 2, 12, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(layout, default_link, set, 4, io, io, io, io);
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	CHECK(n.assignment().shard() == 4 && layout.last_stage(4));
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
	n.message(2 * S + 1, record_msg(r, 10));	// node 10, level with it: this node, the lower-numbered, first
	const RequestDelivery &d = n.requests().at(1);
	const NodeRequest &c = d.request;
	CHECK(groups_of(n, d).pool(4) == std::vector<int>({ 4, 10 }));
	// at a lost value, it would take a KV cache now: of its step 0's input, pulled, the nodes that make it (2, 8, on
	// shard 2) say they are beyond it, node 10 that it has it not; its coordinator (12) polls every period
	std::map<int, uint32_t> counter{ { 10, 1 } };
	auto say = [&](uint64_t t, int x, const std::vector<ValueName> &no) {
		NodeRecord rx;
		rx.shard = layout.home(x);
		rx.ready = true;
		rx.version = 1u << 20;
		rx.counter = ++counter[x];
		rx.requests = { RequestStatus{ 1, make_attempt(1, -1), x == 10 ? -1 : 2, true } };
		Msg m = record_msg(rx, x, no.empty() ? rec_periodic : rec_no, 1);
		m.h.attempt = make_attempt(1, -1);
		m.data = record_data(rx, no);
		n.message(t, std::move(m));
	};
	uint64_t t = 2 * S + 2;
	for (; t < 6 * S && !c.wait().lost(); t += n.tick_ns()) {
		if (t % S < n.tick_ns()) {
			for (int x : { 2, 8, 10 })
				say(t, x, {});
			n.message(t, poll_msg(1, make_attempt(1, -1), -1, -1, {}, 12));
		}
		io.out.clear();
		n.tick(t);
		for (const auto &[x, ws] : pulls_of(io)) {
			std::vector<ValueName> no;
			for (const PullItem &w : ws) {
				ValueName said = w.name;
				if (x != 10)	// a maker
					said.kind |= name_beyond;
				no.push_back(said);
			}
			say(t, x, no);
		}
	}
	CHECK(c.kv_cache().held() && c.wait().lost() && !can_progress(n, c));
	io.out.clear();
	n.message(t, kv_cache_from(10, 4, make_attempt(1, -1), 3, Snapshot{ 1, 7, 4, {} }));
	CHECK(io.restores == 1 && c.kv_cache().done() == 3 && can_progress(n, c) && io.logged("one it could not progress from"));
	CHECK(groups_of(n, d).pool(4) == std::vector<int>({ 10, 4 }));	// catching up: behind
	const std::vector<RequestStatus> told = told_status(io, 10);
	CHECK(told.size() == 1 && n.counts().catch_ups == 1);
	CHECK(told[0].done == 3 && told[0].can_progress && told[0].for_pushing == catching_said);
}
