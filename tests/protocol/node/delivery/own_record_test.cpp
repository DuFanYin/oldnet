// Tests of a node's own record (protocol/node/delivery/own_record.h).
#include "tests/protocol/harness.h"

using namespace protocol;

// Recompute (ShardSummary::must_make): a node's record says whether it holds its next step's input (RequestStatus::has_input), as
// Computing::begin_step takes it. Node 6 (stage 1) is given stage 0's output of step 1: at -1, its next step is 0, whose input it
// does not hold. Then step 0's: it computes step 0, and so holds that input (taken by the step)
TEST(has_input)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(layout, default_link, set, 6, io, io, io, io);	// shard 2: stage 1
	n.start(1 * S, 1, layout.stores[6]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	auto give = [&](uint64_t t, int32_t step) {
		WireWriter w;	// stage 0's output of a step: M, last, the token, the bytes
		w.put<int32_t>(1);
		w.put<int32_t>(7);
		w.put<int32_t>(5);
		w.put<int32_t>(0);
		Msg m = make_msg(MsgKind::value, 1, 0, 0, 1);
		name_value(m.h, ValueName{ v_hidden, 0, 0, step });
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 0;
		m.h.pos = step;
		m.h.T = 1;
		m.data = w.d;
		n.message(t, std::move(m));
	};
	auto said = [&]() -> RequestStatus {
		const NodeRecord r = n.own_record().record(false, 1);
		return r.requests.size() == 1 ? r.requests[0] : RequestStatus{};
	};
	give(2 * S, 1);
	n.tick(2 * S + 1);
	CHECK(said().done == -1 && said().can_progress && !said().has_input && !n.requests().at(1).request.computing().on());
	give(3 * S, 0);
	n.tick(3 * S + 1);
	CHECK(n.requests().at(1).request.computing().on() && n.requests().at(1).request.computing().step() == 0);
	CHECK(said().done == -1 && said().has_input);
}
