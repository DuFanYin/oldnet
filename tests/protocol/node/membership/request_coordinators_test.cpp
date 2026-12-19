// Tests of a request's coordinators as a node knows them (protocol/node/membership/request_coordinators.h): when the request expires, when the node takes the coordinator's role over.
#include <algorithm>
#include <set>

#include "tests/protocol/harness.h"

using namespace protocol;

// A request lives on a node while a coordinator's message reached it, itself or through other nodes
// (whose messages say how long ago that was: they cannot make it newer), within expire_s
TEST(expiry)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(layout, default_link, set, 4, io, io, io, io);
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
	n.tick(12 * S);
	CHECK(n.requests().count(1) && n.requests().at(1).coordinators.age(n.clock().now()) == 10);
	// a node heard from the coordinator 100 s before its message: the request lives until 802 s
	auto from_node = [&](uint64_t t, uint32_t request_id, uint16_t age) {
		Msg m = make_msg(MsgKind::pull, request_id, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.h.age = age;
		m.data = ask_data({ ValueName{ v_request, 0, 0, 0 } });
		n.message(t, std::move(m));
	};
	from_node(302 * S, 1, 100);
	from_node(400 * S, 1, 390);	// older than what the node has: nothing changes
	n.tick(700 * S);
	CHECK(n.requests().count(1) && n.requests().at(1).coordinators.age(n.clock().now()) == 498);
	n.tick(801 * S);
	CHECK(n.requests().count(1));
	n.tick(803 * S);
	CHECK(!n.requests().count(1));
	// what a node heard of a coordinator 600 s ago or more does not start a request here
	from_node(804 * S, 2, 600);
	CHECK(!n.requests().count(2));
	from_node(805 * S, 2, 599);
	CHECK(n.requests().count(2));
}

// When a node takes the role over (RequestCoordinators::takes_over), judged every tick (1 ms here): at the request's start
// (from its requester) the first in the order at once, the others as for a failed coordinator; else failure_timeout_ms after
// it last heard of a coordinator, and its place times a round. A node that cannot be spared then waits its place's rounds
// from when it can: two that become able at once keep their order. One cut off from the coordinator but hearing of it
// through others is never due while the coordinator polls.
TEST(takes_over)
{
	const uint64_t failure_timeout = 4 * S, round = 40 * ns_per_ms, tick = ns_per_ms;
	// the first tick from `from` on at which it takes over (a copy: the judging keeps state), spare from `spare_at` on
	auto at = [&](RequestCoordinators r, uint64_t from, uint64_t spare_at = 0) {
		for (uint64_t t = from; t < from + 60 * S; t += tick)
			if (r.takes_over(t, failure_timeout, round, [&] { return t >= spare_at; }))
				return t;
		return (uint64_t)0;
	};
	RequestCoordinators first(10 * S, 0, true), second(10 * S, 1, true);
	CHECK(at(first, 10 * S) == 10 * S);
	CHECK(at(second, 10 * S) == 10 * S + failure_timeout + round);
	first.heard_from(20, 11 * S);		// a coordinator: no more at the start
	first.heard_of(11 * S);
	CHECK(at(first, 11 * S) == 11 * S + failure_timeout);
	first.set_place(3);			// told its place
	CHECK(at(first, 11 * S) == 11 * S + failure_timeout + 3 * round);
	first.set_place(-1);			// one that cannot be spared: its place as it was
	CHECK(first.place() == 3);
	// spared only 2 s after it heard of none for its time: its 3 rounds from then; and place 0 at once then: the order
	// kept between the two
	RequestCoordinators zero(11 * S, 0, false);
	CHECK(at(first, 11 * S, 17 * S) == 17 * S + 3 * round && at(zero, 11 * S, 17 * S) == 17 * S);
	CHECK(at(first, 11 * S, 15 * S) == 11 * S + failure_timeout + 3 * round);	// spared already: as before
	RequestCoordinators learnt(10 * S, 0, false);	// learnt of from a node: not at its start, first or not
	CHECK(at(learnt, 10 * S) == 10 * S + failure_timeout);
	for (uint64_t t = 11; t < 30; t++) {	// the coordinator heard of through others, its age up to two seconds
		learnt.heard_of((t - 2) * S);
		CHECK(!learnt.takes_over(t * S, failure_timeout, round, [] { return true; }));
	}
}
