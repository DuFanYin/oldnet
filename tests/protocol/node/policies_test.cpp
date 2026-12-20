// Tests of the node's policies (protocol/node/policies.h): requests in their prompt at once, when a node takes a coordinator's
// role over, which steps' checkpoints are taken.
#include "tests/protocol/harness.h"

using namespace protocol;

// prompts_at_once: a node of stage 0 has at most prompts_at_once requests in their prompt at once; in the order of the
// requests' keys; it gives one back to an earlier one, unless that one is through step 0 somewhere;
// one heard to be through step 0 is taken up again whatever the limit.
TEST(admit)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.prompts_at_once = 1;
	FakeIo io;
	Node n(layout, default_link, set, 4, io, io, io, io);	// home shard 0, stage 0
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	CHECK(n.assignment().ready() && n.assignment().shard() == 0 && layout.stage(0) == 0 && layout.last_stage(2));
	const uint64_t r1 = make_attempt(1, -1);
	auto request = [&](uint64_t t, uint32_t request_id, uint64_t key) {
		Request q;
		q.key = key;
		q.n_gen = 8;
		q.prompt.assign(20, 5);
		Msg m = request_msg(q, r1, 8, request_id);
		n.message(t, std::move(m));
	};
	std::map<int, uint32_t> counter;
	auto record = [&](uint64_t t, int from, int32_t shard, uint32_t request_id, int32_t done) {
		NodeRecord r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter[from];
		r.requests = { RequestStatus{ request_id, r1, done, true } };
		Msg m = record_msg(r, from);
		n.message(t, std::move(m));
	};
	auto ticks = [&](uint64_t from, uint64_t to) {
		for (uint64_t t = from; t < to; t += n.tick_ns())
			n.tick(t);
	};
	auto started = [&](uint32_t request_id) {
		int k = 0;
		for (const auto &[c, i] : io.jobs)
			k += c == request_id && i == 0;
		return k;
	};
	request(2 * S, 2, 200);
	CHECK(started(2) == 1 && n.policies().holds(n.requests().at(2).request));
	request(2 * S + 1, 3, 300);		// full
	ticks(2 * S + 2, 3 * S);
	CHECK(started(3) == 0 && n.policies().waits(n.requests().at(3).request));
	// an earlier one: request 2 is given back (its step 0 is not done, and not heard done)
	request(3 * S, 1, 100);
	ticks(3 * S + 1, 4 * S);
	const NodeRequest &c1 = n.requests().at(1).request, &c2 = n.requests().at(2).request;
	CHECK(started(1) == 1 && io.logged("gives back request 2 for 1"));
	CHECK(!c2.computing().on() && c2.kv_cache().held() && c2.kv_cache().done() == -1 && n.policies().waits(c2) && started(3) == 0);
	// node 5, of shard 1, has done step 0 of request 2 with this shard's partial sum: it is taken up again
	record(4 * S, 5, 1, 2, 0);
	ticks(4 * S + 1, 5 * S);
	CHECK(n.policies().passed(c2) && started(2) == 2 && n.policies().holds(c1) && n.policies().holds(c2) && started(3) == 0);
	// an earlier one again: it holds two, so giving one back makes no room; it waits
	request(5 * S, 0, 50);
	ticks(5 * S + 1, 6 * S);
	CHECK(started(0) == 0 && n.policies().holds(c1) && n.policies().holds(c2) && n.policies().waits(n.requests().at(0).request));
	// node 6, of the last stage, has done the prompt's last step (step 0) of 2: not through its prompt
	// yet, the values of that step are still kept
	record(6 * S - S / 2, 6, 2, 2, 0);
	ticks(6 * S - S / 2 + 1, 6 * S);
	CHECK(!n.policies().finished(c2) && started(0) == 0);
	// it has done step 1: through; now this node holds one, and gives back 1 (not through step 0), not 2
	record(6 * S, 6, 2, 2, 1);
	ticks(6 * S + 1, 7 * S);
	CHECK(n.policies().finished(c2) && io.logged("gives back request 1 for 0") && started(0) == 1 && started(3) == 0);
	record(7 * S, 6, 2, 0, 1);	// 0 through its prompt: 1 again, 3 after it
	ticks(7 * S + 1, 8 * S);
	CHECK(started(1) == 2 && started(3) == 0);
	record(8 * S, 6, 2, 1, 1);
	ticks(8 * S + 1, 9 * S);
	CHECK(started(3) == 1);
}

// When a node takes the role over (Policies::take_over_due), judged every tick (1 ms here): at the request's start
// (from its requester) the first in the order at once, the others as for a failed coordinator; else failure_timeout_ms after
// it last heard of a coordinator, and its place times a round. A node that cannot be spared then waits its place's rounds
// from when it can: two that become able at once keep their order. One cut off from the coordinator but hearing of it
// through others is never due while the coordinator polls.
TEST(take_over_due)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.failure_timeout_ms = 4000;
	NodeClock clock;
	Directory directory(layout, 0);
	Contacts contacts(layout, set);
	const int shard = 0;
	const bool ready = true;
	const NodeContext node{ layout, set, 0, shard, ready, clock, directory, contacts };
	FakeIo io;
	const std::map<uint32_t, RequestDelivery> requests;
	const uint64_t failure_timeout = ms_ns(set.failure_timeout_ms), round = poll_round_ns(layout, default_link, set), tick = ns_per_ms;
	auto first_tick = [&](uint64_t t) { return (t + tick - 1) / tick * tick; };	// the first tick at or after t
	// the first tick from `from` on at which it takes over (a request new to the policies: no wait of it yet), spare from
	// `spare_at` on
	auto at = [&](const RequestCoordinators &r, uint64_t from, uint64_t spare_at = 0) {
		Policies p(node, default_link, io, requests);
		NodeRequest c;
		c.heard.coordinators = r;
		for (uint64_t t = from; t < from + 60 * S; t += tick) {
			clock.event_at(t);
			if (p.take_over_due(c, [&] { return t >= spare_at; }))
				return t;
		}
		return (uint64_t)0;
	};
	RequestCoordinators first(10 * S, 0, true), second(10 * S, 1, true);
	CHECK(at(first, 10 * S) == 10 * S);
	CHECK(at(second, 10 * S) == first_tick(10 * S + failure_timeout + round));
	first.heard_from(20, 11 * S);		// a coordinator: no more at the start
	first.heard_of(11 * S);
	CHECK(at(first, 11 * S) == 11 * S + failure_timeout);
	first.set_place(3);			// told its place
	CHECK(at(first, 11 * S) == first_tick(11 * S + failure_timeout + 3 * round));
	first.set_place(-1);			// one that cannot be spared: its place as it was
	CHECK(first.place() == 3);
	// spared only 2 s after it heard of none for its time: its 3 rounds from then; and place 0 at once then: the order
	// kept between the two
	RequestCoordinators zero(11 * S, 0, false);
	CHECK(at(first, 11 * S, 17 * S) == first_tick(17 * S + 3 * round) && at(zero, 11 * S, 17 * S) == 17 * S);
	CHECK(at(first, 11 * S, 15 * S) == first_tick(11 * S + failure_timeout + 3 * round));	// spared already: as before
	RequestCoordinators learnt(10 * S, 0, false);	// learnt of from a node: not at its start, first or not
	CHECK(at(learnt, 10 * S) == 10 * S + failure_timeout);
	Policies p(node, default_link, io, requests);
	NodeRequest c;
	for (uint64_t t = 11; t < 30; t++) {	// the coordinator heard of through others, its age up to two seconds
		learnt.heard_of((t - 2) * S);
		c.heard.coordinators = learnt;
		clock.event_at(t * S);
		CHECK(!p.take_over_due(c, [] { return true; }));
	}
}

// The steps a checkpoint is taken at: in the prompt after every checkpoint_every chunks (prompt_checkpoints), at its last
// step and every checkpoint_every tokens after, never at the request's last step; none without checkpoints
TEST(checkpoint_steps)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.checkpoint_every = 8;
	FakeIo io;
	Node n(layout, default_link, set, 4, io, io, io, io);
	auto steps = [&](int32_t M, int32_t last) {	// a request of M steps of prompt, its last step `last`
		std::vector<int32_t> v;
		for (int32_t i = -1; i <= last + 1; i++)
			if (n.policies().checkpoint_due(i, M, last))
				v.push_back(i);
		return v;
	};
	CHECK(steps(7, 30) == (std::vector<int32_t>{ 6, 14, 22 }));	// steps 0-6 the prompt's chunks: none of 8 before its last
	CHECK(steps(40, 60) == (std::vector<int32_t>{ 7, 15, 23, 31, 39, 47, 55 }));	// 40: after every 8th, and at its last
	set.checkpoint_every = 3;
	CHECK(steps(7, 30) == (std::vector<int32_t>{ 2, 5, 6, 9, 12, 15, 18, 21, 24, 27 }));
	set.prompt_checkpoints = false;
	CHECK(steps(7, 30) == (std::vector<int32_t>{ 6, 9, 12, 15, 18, 21, 24, 27 }));
	set.prompt_checkpoints = true;
	set.checkpoint_every = 0;
	CHECK(steps(7, 30).empty());
}
