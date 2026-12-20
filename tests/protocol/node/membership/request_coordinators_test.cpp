// Tests of a request's coordinators as a node knows them (protocol/node/membership/request_coordinators.h): when the request expires.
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
	CHECK(n.requests().count(1) && n.requests().at(1).request.heard.coordinators.age(n.clock().now()) == 10);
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
	CHECK(n.requests().count(1) && n.requests().at(1).request.heard.coordinators.age(n.clock().now()) == 498);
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
