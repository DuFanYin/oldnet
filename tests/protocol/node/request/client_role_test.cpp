// Tests of the request's client's role as a node takes it over and yields it (protocol/node/request/client_role.h).
#include <algorithm>
#include <set>

#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

// The first of the layout's order takes the role at the request's start, once it can be spared (another node of its
// shard heard): it leaves its shard and keeps its weights (nothing loaded again), and its device is asked to hold the
// request's client, from the request it has
void test_takes_client_role()
{
	RoleScene s(layout_first_client(ring_layout(2, 2, 10, 2, 0), 1));
	s.request(3 * S);
	s.n->tick(3 * S + 1);
	CHECK(s.io.begun.empty());			// alone on its shard as it knows it: it cannot be spared
	// (at a request's start the node takes it once the other's record says the request: within a poll period)
	s.mate_heard(3 * S + 2);
	s.n->tick(3 * S + 3);
	CHECK(s.io.begun.size() == 1 && s.io.begun[0].req_id == 1 && s.io.begun[0].request.prompt == s.r.prompt &&
	      s.io.begun[0].request.requester == s.requester && s.io.begun[0].attempt == make_attempt(1, -1));
	const Membership &m = s.n->membership();
	CHECK(m.holds_client(1) && m.shard() == -1 && !m.ready() && m.weights() == s.lay.home(s.x) && s.io.loads == 1);
	CHECK(s.io.logged("takes the client's role over") && s.io.logged("leaves shard"));
	// its record says so: on no shard
	CHECK(s.n->own_record().record(false).shard == -1 && !s.n->own_record().record(false).ready);
}

// The second of the layout's order waits gone_ms and a round at the request's start; a poll from a client after it in
// the order changes nothing; one before it: it yields, back on its shard, ready at once (its weights loaded), and asks
// its neighbours for their records (REC_READY)
void test_yields_client_role()
{
	const Layout lay = ring_layout(2, 2, 10, 2, 0);
	int second = -1;
	for (int x = lay.S; x < lay.N; x++)
		if (layout_place(lay, 1, x) == 1)
			second = x;
	RoleScene s(second);
	s.mate_heard(2 * S);
	s.request(3 * S);
	s.n->tick(3 * S + 1);
	CHECK(s.io.begun.empty());
	const uint64_t due = 3 * S + ms_ns(s.set.gone_ms) + poll_round_ns(s.lay, default_link, s.set);
	s.mate_heard(due - S);
	s.n->tick(due - 1);
	CHECK(s.io.begun.empty());
	s.n->tick(due);
	CHECK(s.io.begun.size() == 1 && s.n->membership().holds_client(1));
	int after = -1;
	for (int x = 0; x < s.lay.N; x++)
		if (x != second && succession_before(1, second, x))
			after = x;
	if (after >= 0) {
		s.n->message(due + S, s.poll_of_client_on(after, due + S));
		CHECK(s.io.ended.empty() && s.n->membership().holds_client(1));
	}
	const size_t out_before = s.io.out.size();
	s.n->message(due + 2 * S, s.poll_of_client_on(layout_first_client(s.lay, 1), due + 2 * S));
	CHECK(s.io.ended == std::vector<uint32_t>{ 1 } && !s.n->membership().holds_clients());
	CHECK(s.n->membership().shard() == s.lay.home(second) && s.n->membership().ready() && s.io.loads == 1);
	CHECK(s.io.logged("this one yields") && s.io.logged(", ready"));
	bool asked = false;
	for (size_t i = out_before; i < s.io.out.size(); i++)
		asked = asked || (s.io.out[i].second.h.type == K_RECORD && why_of(s.io.out[i].second) == REC_READY);
	CHECK(asked);
}
