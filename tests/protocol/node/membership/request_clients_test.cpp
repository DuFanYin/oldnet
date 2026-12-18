// Tests of a request's clients as a node knows them (protocol/node/membership/request_clients.h): when the request expires, when the node takes the client's role over.
#include <algorithm>
#include <set>

#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

// A request lives on a node while a client's message reached it, itself or through other nodes
// (whose messages say how long ago that was: they cannot make it newer), within expire_s
void test_expiry()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
	n.tick(12 * S);
	CHECK(n.requests().count(1) && n.requests().at(1).clients.age(n.clock().now()) == 10);
	// a node heard from the client 100 s before its message: the request lives until 802 s
	auto from_node = [&](uint64_t t, uint32_t req_id, uint16_t age) {
		Msg m = make_msg((uint16_t)K_PULL, req_id, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.h.age = age;
		m.data = ask_data({ ValueName{ V_REQ, 0, 0, 0 } });
		n.message(t, std::move(m));
	};
	from_node(302 * S, 1, 100);
	from_node(400 * S, 1, 390);	// older than what the node has: nothing changes
	n.tick(700 * S);
	CHECK(n.requests().count(1) && n.requests().at(1).clients.age(n.clock().now()) == 498);
	n.tick(801 * S);
	CHECK(n.requests().count(1));
	n.tick(803 * S);
	CHECK(!n.requests().count(1));
	// what a node heard of a client 600 s ago or more does not start a request here
	from_node(804 * S, 2, 600);
	CHECK(!n.requests().count(2));
	from_node(805 * S, 2, 599);
	CHECK(n.requests().count(2));
}

// When a node takes the role over (RequestClients::takes_over_at): at the request's start (from its requester) the first
// in the order at once, the others as for a client gone; else gone_ms after it last heard of a client, and its place
// times a round. One cut off from the client but hearing of it through others is never due while the client polls.
void test_takes_over_at()
{
	const uint64_t gone = 4 * S, round = 40 * MS;
	RequestClients first(10 * S, 0, true), second(10 * S, 1, true);
	CHECK(first.takes_over_at(gone, round) == 10 * S);
	CHECK(second.takes_over_at(gone, round) == 10 * S + gone + round);
	first.heard_from(20, 11 * S);		// a client: no more at the start
	first.heard_of(11 * S);
	CHECK(first.takes_over_at(gone, round) == 11 * S + gone);
	first.placed(3);			// told its place
	CHECK(first.takes_over_at(gone, round) == 11 * S + gone + 3 * round);
	first.placed(-1);			// one that cannot be spared: its place as it was
	CHECK(first.place() == 3);
	RequestClients learnt(10 * S, 0, false);	// learnt of from a node: not at its start, first or not
	CHECK(learnt.takes_over_at(gone, round) == 10 * S + gone);
	for (uint64_t t = 11; t < 30; t++) {	// the client heard of through others, its age up to two seconds
		learnt.heard_of((t - 2) * S);
		CHECK(learnt.takes_over_at(gone, round) > t * S);
	}
}
