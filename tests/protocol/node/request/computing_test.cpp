// Tests of computing a step (protocol/node/step/computing.h): the compute side's sum, its steps again, an input that does not fit.
#include "tests/protocol/harness.h"

using namespace protocol;

// While the compute side adds an all-reduce's partial sums whole, it goes on with the sum it makes: a sum that comes
// from a node meanwhile (the same bits) is kept, not given to it, and the all-reduce ends once the compute side gives
// its sum back
TEST(sum_while_adding)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.slices_save_ms = 1e9;	// partial sums whole
	FakeIo io;
	Node n(layout, default_link, set, 4, io, io, io, io);	// shard 0: stage 0, with shard 1
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	q.tokens = { 70, 71, 72, 73, 74 };
	Msg rq = request_msg(q, make_attempt(1, -1), 8);
	n.message(2 * S, std::move(rq));
	const NodeRequest &c = n.requests().at(1).request;
	CHECK(c.computing().on() && c.computing().step() == 0);
	uint64_t t = 2 * S;
	auto value = [&](ValueName nm, std::vector<char> d) {
		Msg m = make_msg(MsgKind::value, 1, 0, nm.step, 1);
		name_value(m.h, nm);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	const ValueName other{ v_partial, 0, 1, 0 }, sum{ v_sum, 0, 0, 0 };
	n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3 });
	value(other, { 4 });
	CHECK(io.adds.size() == 1 && io.sums.size() == 1 && c.computing().adding() == 0);
	value(sum, { 7 });
	CHECK(io.sums.size() == 1 && c.computing().allreduce() == 0 && c.computing().adding() == 0 && c.values().has(sum));
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 1 && c.computing().allreduce() == -1 && c.computing().allreduces_done() == 1 && c.values().at(sum).mine);
	CHECK(!io.logged("WRONG"));
}

// The compute side is told whether the request's next step is of as many tokens (StepJob::again), so that it
// builds a step's graphs to be kept only when they are to be run again. Stage 0 has it from the request's
// steps, the next stage from its input's header (again_flag), as the stage before was told. A prompt of 25
// tokens in chunks of 8 is cut 8, 8, 7, 2; then two generated tokens' steps, the last followed by none.
TEST(steps_again)
{
	const std::vector<bool> want = { true, false, false, false, true, false };
	CHECK(RequestSteps(25, 8).M() == 4 && RequestSteps(25, 8).T(2) == 7);
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.chunks_in_flight = 4;	// the last stage tells stage 0 nothing here: all four chunks in flight
	FakeIo io, io1;
	Node n(layout, default_link, set, 4, io, io, io, io);	// shard 0: stage 0
	Node n1(layout, default_link, set, 6, io1, io1, io1, io1);	// shard 2: stage 1, of the same rank
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	n1.start(1 * S, 1, layout.stores[6]);
	n1.loaded(1 * S + 1, n1.assignment().load_epoch(), true);
	uint64_t t = 2 * S;
	NodeRecord r;		// node 6, told to node 4: it hands its steps on to node 6
	r.shard = 2;
	r.ready = true;
	r.version = 1u << 20;
	r.counter = 1;
	n.message(++t, record_msg(r, 6));
	Request q;
	q.n_gen = 3;
	q.chunk_len = 8;
	q.prompt.assign(25, 5);
	n.message(++t, request_msg(q, make_attempt(1, -1), 8));
	for (int32_t step = 0; step < 6; step++) {
		const NodeRequest &c = n.requests().at(1).request;
		if (step >= 4) {	// a generated token's step: the token of the step before, from the last stage
			Msg tk = make_msg(MsgKind::value, 1, 0, 0, 1);
			name_value(tk.h, ValueName{ v_token, 0, 0, step - 1 });
			tk.h.attempt = make_attempt(1, -1);
			tk.h.aux2 = 1;
			tk.h.src = 6;
			tk.data.resize(4);
			const int32_t tok = 9;
			memcpy(tk.data.data(), &tok, 4);
			n.message(++t, std::move(tk));
		}
		CHECK(c.computing().on() && c.computing().step() == step);
		StepResult d;
		d.hidden = { 1 };
		n.done(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), step, std::move(d));
	}
	CHECK(io.jobs.size() == 6 && io.again == want);
	// what it handed on: again_flag as it was told, each one datagram, once (no parity); given to node 6, which is told
	// the same
	int handed = 0;
	for (const auto &[x, m] : io.out)
		if (x == 6 && m.h.type == MsgKind::value && name_of(m.h).kind == v_hidden) {
			const int32_t step = name_of(m.h).step;
			CHECK(step == handed && ((m.h.flags & again_flag) != 0) == want[step]);
			handed++;
			n1.message(++t, Msg(m));
			const NodeRequest &c1 = n1.requests().at(1).request;
			CHECK(c1.computing().on() && c1.computing().step() == step);
			n1.done(++t, n1.assignment().load_epoch(), 1, c1.kv_cache().version(), step, StepResult{});
		}
	CHECK(handed == 6 && io1.again == want);
	CHECK(!io.logged("WRONG") && !io1.logged("WRONG"));
}

// An input that does not fit the KV cache (a position other than the KV cache's) is logged once and dropped,
// to be pulled again; not logged on every tick
TEST(wrong_input_dropped)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(layout, default_link, set, 6, io, io, io, io);	// shard 2: stage 1
	n.start(1 * S, 1, layout.stores[6]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	WireWriter w;	// stage 0's output of step 0: M, last, the token, the bytes
	w.put<int32_t>(1);
	w.put<int32_t>(7);
	w.put<int32_t>(5);
	w.put<int32_t>(0);
	Msg m = make_msg(MsgKind::value, 1, 0, 0, 1);
	name_value(m.h, ValueName{ v_hidden, 0, 0, 0 });
	m.h.attempt = make_attempt(1, -1);
	m.h.src = 0;
	m.h.pos = 3;		// the KV cache is at position 0
	m.h.T = 1;
	m.data = w.d;
	n.message(2 * S, std::move(m));
	for (uint64_t t = 2 * S; t < 3 * S; t += n.tick_ns())
		n.tick(t);
	int wrong = 0;
	for (const std::string &l : io.lines)
		wrong += l.find("WRONG") != std::string::npos;
	const NodeRequest &c = n.requests().at(1).request;
	CHECK(wrong == 1 && !c.values().has(ValueName{ v_hidden, 0, 0, 0 }) && !c.computing().on() && io.jobs.empty());
}
