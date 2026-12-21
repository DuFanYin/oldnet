// Tests of the request's coordinator's role as a node takes it over and steps down (protocol/node/request/coordinator_role.h).
#include <algorithm>
#include <set>

#include "tests/protocol/harness.h"

using namespace protocol;

// The first of the layout's order takes the role at the request's start, once it can be spared (another node of its
// shard heard): it leaves its shard and keeps its weights (nothing loaded again), and its device is asked to hold the
// request's coordinator, from the request it has
TEST(takes_coordinator_role)
{
	RoleScene s(layout_first_coordinator(ring_layout(2, 2, 10, 2), 1));
	s.request(3 * S);
	s.n->tick(3 * S + 1);
	CHECK(s.io.begun.empty());			// alone on its shard as it knows it: it cannot be spared
	// (at a request's start the node takes it once the other's record says the request: within a poll period)
	s.mate_heard(3 * S + 2);
	s.n->tick(3 * S + 3);
	CHECK(s.io.begun.size() == 1 && s.io.begun[0].request_id == 1 && s.io.begun[0].request.prompt == s.r.prompt &&
	      s.io.begun[0].request.requester == s.requester && s.io.begun[0].attempt == make_attempt(1, -1));
	const Assignment &m = s.n->assignment();
	CHECK(m.holds_coordinator(1) && m.shard() == -1 && !m.ready() && m.weights() == s.layout.home(s.x) && s.io.loads == 1);
	CHECK(s.io.logged("takes the coordinator's role over") && s.io.logged("leaves shard"));
	// its record says so: on no shard
	CHECK(s.n->own_record().record(false).shard == -1 && !s.n->own_record().record(false).ready);
}

// The second of the layout's order waits failure_timeout_ms and a round at the request's start; a poll from a coordinator after it in
// the order changes nothing; one before it: it steps down, back on its shard, ready at once (its weights loaded), and asks
// its neighbours for their records (rec_ready)
TEST(yields_coordinator_role)
{
	const Layout layout = ring_layout(2, 2, 10, 2);
	int second = -1;
	for (int x = layout.S; x < layout.N; x++)
		if (layout_place(layout, 1, x) == 1)
			second = x;
	RoleScene s(second);
	s.mate_heard(2 * S);
	s.request(3 * S);
	s.n->tick(3 * S + 1);
	CHECK(s.io.begun.empty());
	const uint64_t due = 3 * S + ms_ns(s.set.failure_timeout_ms) + poll_round_ns(s.layout, default_link, s.set);
	s.mate_heard(due - S);
	s.n->tick(due - 1);
	CHECK(s.io.begun.empty());
	s.n->tick(due);
	CHECK(s.io.begun.size() == 1 && s.n->assignment().holds_coordinator(1));
	int after = -1;
	for (int x = 0; x < s.layout.N; x++)
		if (x != second && succession_before(1, second, x))
			after = x;
	if (after >= 0) {
		s.n->message(due + S, s.poll_of_coordinator_on(after, due + S));
		CHECK(s.io.ended.empty() && s.n->assignment().holds_coordinator(1));
	}
	const size_t out_before = s.io.sent().size();
	s.n->message(due + 2 * S, s.poll_of_coordinator_on(layout_first_coordinator(s.layout, 1), due + 2 * S));
	CHECK(s.io.ended == std::vector<uint32_t>{ 1 } && !s.n->assignment().holds_coordinators());
	CHECK(s.n->assignment().shard() == s.layout.home(second) && s.n->assignment().ready() && s.io.loads == 1);
	CHECK(s.io.logged("this one steps down") && s.io.logged(", ready"));
	bool asked = false;
	for (size_t i = out_before; i < s.io.sent().size(); i++)
		asked = asked || (s.io.sent()[i].second.h.type == MsgKind::record && why_of(s.io.sent()[i].second) == rec_ready);
	CHECK(asked);
}
