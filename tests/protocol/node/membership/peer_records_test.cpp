// Tests of the others' records of a request (protocol/node/membership/peer_records.h).
#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

// What a node's record tells of a request is its progress on the shard it is on. Once its record has
// another version (it has moved or restarted: its state is gone), that progress counts no more, on its old
// shard or its new one; its record at the new version tells how far it is there. The step the last stage has done
// in the attempt stays all the same (item 137): the node did it.
void test_peer_moved()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();	// shards 0 and 1 of stage 0, 2 and 3 of the last stage
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// shard 0
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	const uint64_t a = make_attempt(1, -1);
	n.message(2 * S, request_msg(q, a, 8));
	const NodeRequest &c = n.requests().at(1);
	auto told = [&](uint64_t t, int x, int32_t on, uint64_t version, const std::vector<RequestStatus> &said) {
		NodeRecord r;
		r.shard = on;
		r.ready = true;
		r.version = version;
		r.counter = 1;
		r.requests = said;
		n.message(t, record_msg(r, x));
	};
	const uint64_t v = (uint64_t)1 << 32;
	told(3 * S, 1, 1, v, { RequestStatus{ 1, a, 5, true } });	// node 1 on shard 1, through step 5
	told(3 * S, 3, 1, v, { RequestStatus{ 1, a, 2, true } });	// node 3 on shard 1 too
	told(3 * S, 6, 2, v, { RequestStatus{ 1, a, 3, true } });	// node 6 on shard 2, through step 3
	const ValueName hidden{ V_HIDDEN, 0, 1, 4 };			// stage 1's output of step 4
	CHECK(c.peers.top(c.attempt) == 3 && !n.pull_timing().made(c, hidden) && pushes_by_record(n, c));
	// node 1 has moved to shard 3, node 3 to this node's shard: their new records passed on by node 2
	n.message(4 * S, passed_on_msg({ { 1, 3, true, v + 1 }, { 3, 0, true, v + 1 } }, 2));
	CHECK(c.peers.top(c.attempt) == 3 && !n.pull_timing().made(c, hidden) && pushes_by_record(n, c));
	// node 6 has restarted: its record does not tell of the request, and what it said is forgotten; the last stage
	// did step 3 all the same
	told(5 * S, 6, 2, (uint64_t)2 << 32, {});
	CHECK(!c.peers.of(6) && c.peers.top(c.attempt) == 3 && !n.pull_timing().made(c, hidden));
	// node 1's own record at its new version: through step 4 on shard 3
	told(6 * S, 1, 3, v + 1, { RequestStatus{ 1, a, 4, true } });
	CHECK(c.peers.top(c.attempt) == 4 && n.pull_timing().made(c, hidden));
}
