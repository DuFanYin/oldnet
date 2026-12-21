// Tests of where a request's values can be (protocol/node/request/locations.h).
#include "tests/protocol/harness.h"

using namespace protocol;

// The locations are kept while the evidence they are drawn from is as it was, and drawn again once it changes: a node
// that becomes ready on the shard that makes a value is among the value's locations at once (the directory's change), and
// one that has failed is no longer among those alive (the contacts'): node 0, of this node's shard, silent two poll
// periods, is asked for its record, and does not answer
TEST(locations_by_evidence)
{
	const Layout layout = ring_layout(2, 2, 8, 2);
	const Settings set = settings_for_tests();
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);	// home shard 0, of stage 0
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Request q;
	q.n_gen = 4;
	q.prompt.assign(20, 5);
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
	const NodeRequest &c = n.requests().at(1).request;
	const NodeContext &node = n.assignment().context();
	const ValueName p{ v_partial, 0, 0, 0 };	// shard 0's partial sum of step 0: its nodes make it
	NodeRecord r;		// node 0, heard: on shard 0, not ready yet
	r.shard = 0;
	r.version = 1u << 20;
	r.counter = 1;
	n.message(3 * S, record_msg(r, 0));
	Locations places;
	CHECK(places.of(c, node, p, false).empty() && places.alive_of(c, node, p).empty());
	r.ready = true;		// ... ready there now: the directory has changed, and nothing else
	r.version++;
	r.counter++;
	n.message(3 * S + 1, record_msg(r, 0));
	const std::vector<int> mine = places.of(c, node, p, false);
	CHECK(mine == std::vector<int>{ 0 }, std::format("{} locations", mine.size()));
	CHECK(places.alive_of(c, node, p) == std::vector<int>{ 0 });
	const uint64_t asked = 3 * S + 1 + 2 * ms_ns(set.poll_ms);
	n.tick(asked);		// silent two periods: its record asked for
	CHECK(places.alive_of(c, node, p) == std::vector<int>{ 0 });
	n.tick(asked + ms_ns(set.failure_timeout_ms) + 1);	// nothing from node 0 since
	CHECK(places.of(c, node, p, false) == std::vector<int>{ 0 } && places.alive_of(c, node, p).empty());
}
