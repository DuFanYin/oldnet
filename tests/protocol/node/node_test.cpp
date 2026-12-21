// Tests of a request's life on a node (protocol/node/node.h): its shape, its end, the compute side's and the storage's answers.
#include "tests/protocol/harness.h"

using namespace protocol;

// The prompt's steps and the last step are part of the request: a node learns them once, and a
// snapshot from a node that does not know them (one that has just restarted and has not the request
// yet) does not take them away. Found by a random run (seed 403303): the node then numbered the
// tokens a coordinator handed in from the wrong step.
TEST(shape_learned_once)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	CHECK(n.assignment().ready() && n.assignment().shard() == 0);
	auto request = [&](uint64_t t, uint64_t attempt, std::vector<int32_t> have) {
		Request q;
		q.n_gen = 8;
		q.prompt.assign(20, 5);
		q.tokens = std::move(have);
		Msg m = request_msg(q, attempt, 8);
		n.message(t, std::move(m));
	};
	request(2 * S, make_attempt(1, -1), {});
	CHECK(n.requests().count(1) && n.requests().at(1).request.shape().has_request() && n.requests().at(1).request.shape().M() == 1 && n.requests().at(1).request.shape().last() == 7);
	// assigned to shard 1 (node 0 stays on shard 0, as far on: a lower number): every KV cache goes, the request is still
	// known
	Msg a = assign_msg(1, n.assignment().version(), 8, { NodeProgress{ 1, 0, make_attempt(1, -1), -1 } });
	n.message(3 * S, std::move(a));
	n.loaded(3 * S + 1, n.assignment().load_epoch(), true);
	CHECK(n.assignment().ready() && n.assignment().shard() == 1 && io.loads == 2 && !n.requests().at(1).request.kv_cache().held() && n.requests().at(1).request.shape().M() == 1);
	// the empty KV cache from a node of shard 1 that knows neither number
	n.message(4 * S, kv_cache_from(1, 1, make_attempt(1, -1), -1, Snapshot{ -1, -1, 0, {} }));
	CHECK(io.restores == 1 && n.requests().at(1).request.kv_cache().held() && n.requests().at(1).request.kv_cache().done() == -1);
	CHECK(n.requests().at(1).request.shape().M() == 1 && n.requests().at(1).request.shape().last() == 7);
	// the coordinator recomputes with three tokens: they are the tokens of steps 0, 1, 2
	request(5 * S, make_attempt(2, -1), { 70, 71, 72 });
	const auto &ys = n.requests().at(1).request.values().tokens();
	CHECK(ys.size() == 3 && ys.count(0) && ys.at(0).token == 70 && ys.at(1).token == 71 && ys.at(2).token == 72);
	CHECK(!io.logged("WRONG"));
	// two who know and do not agree: said aloud, and the node keeps what it had
	n.message(6 * S, kv_cache_from(1, 1, make_attempt(2, -1), 5, Snapshot{ 3, 9, 0, {} }));
	CHECK(io.logged("WRONG") && n.requests().at(1).request.shape().M() == 1 && n.requests().at(1).request.shape().last() == 7);
}

// poll_done: a coordinator's poll that says it has every token: the node lets the request go (its KV cache, values and
// checkpoints), says nothing more of it in its record, keeps its tokens and answers a pull of one, and does
// nothing more for it (a later attempt, its ticks)
TEST(request_over)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);	// home shard 0, of stage 0
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(20, 5);
	q.tokens = { 70, 71 };
	const uint64_t r1 = make_attempt(1, -1);
	n.message(2 * S, request_msg(q, r1, 8));
	const NodeRequest &c = n.requests().at(1).request;
	CHECK(c.kv_cache().held() && c.computing().on() && c.values().tokens().size() == 2 && io.jobs.size() == 1);
	Snapshot sv;
	sv.M = 1;
	sv.last = 7;
	sv.n_past = 22;
	sv.blob = std::vector<char>(8, 2);
	Msg cp = make_msg(MsgKind::checkpoint, 1, 0, 0, 0);
	cp.h.attempt = r1;
	cp.h.src = 0;
	cp.h.to = 0;
	cp.h.step = 2;
	cp.data = pack_snapshot(sv);
	n.message(2 * S + 1, std::move(cp));
	CHECK(io.flash.size() == 1 && n.checkpoints().of(1));
	auto poll = [&](uint64_t t, uint16_t flags) {
		Msg m = make_msg(MsgKind::poll, 1, 0, 0, 0);
		m.h.attempt = r1;
		m.h.src = 8;
		m.h.step = 1;
		m.h.pos = -1;
		m.h.flags = flags;
		io.forget_sent();
		n.message(t, std::move(m));
	};
	NodeRecord rec;
	std::vector<ValueName> names;
	poll(3 * S, 0);
	CHECK(!c.over() && io.sent().size() == 1 && read_record(io.sent()[0].second, rec, names) && rec.requests.size() == 1);
	poll(4 * S, poll_done);
	CHECK(c.over() && !c.kv_cache().held() && !c.computing().on() && (c.values().size() == 0) && c.values().tokens().size() == 2);
	CHECK(!n.checkpoints().of(1) && io.drops == 1 && io.logged("request 1 is over"));
	// its record says it is over, nothing else of it (told on: Drop)
	CHECK(io.sent().size() == 1 && read_record(io.sent()[0].second, rec, names) && rec.requests.size() == 1 && rec.requests[0].over &&
	      rec.checkpoints.empty());
	// nothing more is done for it: a later attempt, a checkpoint, a value, a KV cache given are not taken; its ticks
	// ask nobody for anything (a node without its KV cache asks for one: KV cache transfer)
	const size_t jobs = io.jobs.size();
	io.forget_sent();
	n.message(5 * S, request_msg(q, make_attempt(2, -1), 8));
	CHECK(c.attempt() == r1 && !c.kv_cache().held() && io.jobs.size() == jobs);
	Msg cp2 = make_msg(MsgKind::checkpoint, 1, 0, 0, 0);
	cp2.h.attempt = r1;
	cp2.h.src = 0;
	cp2.h.to = 0;
	cp2.h.step = 2;
	cp2.data = pack_snapshot(sv);
	n.message(5 * S + 1, std::move(cp2));
	CHECK(!n.checkpoints().of(1) && io.flash.empty());
	Msg v = make_msg(MsgKind::value, 1, 0, 3, 1);
	name_value(v.h, ValueName{ v_partial, 0, 1, 3 });
	v.h.attempt = r1;
	v.h.src = 5;
	v.data = std::vector<char>(8, 1);
	n.message(5 * S + 2, std::move(v));
	CHECK((c.values().size() == 0));
	sv.n_past = 23;
	n.message(5 * S + 3, kv_cache_from(0, 0, r1, 3, sv));
	CHECK(!c.kv_cache().held());
	NodeRecord r0;	// node 0, ready on shard 0: a node to ask for the KV cache
	r0.shard = 0;
	r0.ready = true;
	r0.version = 1u << 20;
	n.message(5 * S + 4, record_msg(r0, 0));
	bool has0 = false;
	for (int x : n.directory().ready_on(0))
		has0 = has0 || x == 0;
	CHECK(has0);
	n.tick(6 * S);
	n.tick(7 * S);
	n.tick(9 * S);
	int asked = 0;
	for (const auto &[to, m] : io.sent())
		asked += m.h.request_id == 1 && m.h.type != MsgKind::record;
	CHECK(io.jobs.size() == jobs && !c.kv_cache().held() && c.over() && asked == 0);
	// a pull of a token it keeps is answered
	Msg pm = make_msg(MsgKind::pull, 1, 0, 0, 0);
	pm.h.attempt = r1;
	pm.h.src = 8;
	const int32_t first = c.values().tokens().begin()->first;
	pm.data = ask_data({ ValueName{ v_token, 0, 0, first } });
	io.forget_sent();
	n.message(10 * S, std::move(pm));
	CHECK(io.sent().size() == 1 && io.sent()[0].first == 8 && name_of(io.sent()[0].second.h) == (ValueName{ v_token, 0, 0, first }));
	CHECK(!io.logged("WRONG"));
}

// The compute side's and the storage's answers (io.h): a sum that cannot be made, a KV cache the
// compute side lost, late answers, a checkpoint not kept; the KV cache given to a node of the shard; a
// request too long for the nodes' memory.
TEST(contract)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.n_ctx = 40;
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);	// shard 0: stage 0, with shard 1; node 0 is on shard 0 too
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	uint64_t t = 2 * S;
	auto request = [&](int m, int n_gen, uint32_t r) {
		Request q;
		q.n_gen = n_gen;
		q.prompt.assign(m, 5);
		Msg rq = request_msg(q, make_attempt(1, -1), 8, r);
		n.message(++t, std::move(rq));
	};
	// request 2: 36 prompt tokens and 6 to generate need 41 positions: not taken, said once
	request(36, 6, 2);
	request(36, 6, 2);
	CHECK(n.requests().count(2) && !n.requests().at(2).request.shape().has_request() && io.jobs.empty());
	int said = 0;
	for (const std::string &l : io.lines)
		said += l.find("do not fit") != std::string::npos;
	CHECK(said == 1);
	request(36, 5, 1);		// request 1: 40, taken
	const RequestDelivery &d = n.requests().at(1);
	const NodeRequest &c = d.request;
	CHECK(c.shape().has_request() && c.computing().on() && c.computing().step() == 0);
	auto value = [&](ValueName nm, std::vector<char> d) {
		Msg m = make_msg(MsgKind::value, 1, 0, nm.step, 1);
		name_value(m.h, nm);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	const ValueName mine{ v_partial, 0, 0, 0 }, other{ v_partial, 0, 1, 0 };
	NodeRecord r5;		// node 5 ready on shard 1: its partial sums pushed to it
	r5.shard = 1;
	r5.ready = true;
	r5.version = 1u << 20;
	r5.counter = 1;
	r5.requests.push_back(RequestStatus{ 1, make_attempt(1, -1), -1, true });
	n.message(++t, record_msg(r5, 5));
	// partial sums that do not add up (of two sizes): said, the other shard's goes and is waited for again, its own
	// stays; none given to the compute side
	n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3 });
	value(other, { 4, 4 });
	CHECK(io.logged("do not add up") && io.adds.empty() && c.computing().allreduce() == 0 && c.values().has(mine) && !c.values().has(other));
	CHECK((*c.values().at(mine).data) == std::vector<char>{ 3 });
	CHECK(c.wait().values() == std::vector<ValueName>{ other });
	value(other, { 4 });
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 1 && io.sums[0][0] == 7 && c.computing().allreduce() == -1);
	// a sum given back again, or of the KV cache before: nothing changes
	io.adds.back().sum = { 9 };
	io.to_give = { io.adds.back() };
	io.give_sums(n, ++t);
	io.adds.back().kv_cache_version--;
	io.adds.back().allreduce = 1;
	io.to_give = { io.adds.back() };
	io.give_sums(n, ++t);
	const ValueName s0{ v_sum, 0, 0, 0 };	// kept with its own partial sum (until the next all-reduce's sum)
	CHECK(c.computing().has_sum(0) && !c.computing().has_sum(1) && c.values().size() == 2 && c.values().has(s0) && (*c.values().at(s0).data)[0] == 7 && c.values().has(mine));
	// late answers: of the KV cache before (KV cache version), of the shard before (load epoch)
	n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version() - 1, 0, 1, { 1 });
	n.partial_out(++t, n.assignment().load_epoch() - 1, 1, c.kv_cache().version(), 0, 1, { 1 });
	CHECK(c.computing().allreduce() == -1 && c.values().size() == 2);
	n.done(++t, n.assignment().load_epoch(), 1, c.kv_cache().version() - 1, 0, StepResult{});
	n.done(++t, n.assignment().load_epoch() - 1, 1, c.kv_cache().version(), 0, StepResult{});
	CHECK(c.computing().on() && c.kv_cache().done() == -1);
	step_done(n, ++t, 1, c.kv_cache().version(), 0);
	CHECK(c.kv_cache().done() == 0 && !c.computing().on());	// step 1's input is step 0's token, from the last stage
	n.loaded(++t, n.assignment().load_epoch() - 1, false);	// a shard load long replaced: nothing
	CHECK(n.assignment().ready() && n.assignment().shard() == 0);
	// the KV cache asked for by node 0 of its shard: taken between steps, given as a checkpoint is
	auto ask0 = [&](uint64_t at) {
		Msg rq = make_msg(MsgKind::kv_cache_ask, 1, (uint32_t)no_step, 0, 0);
		rq.h.attempt = make_attempt(1, -1);
		rq.h.src = 0;
		rq.h.from = 0;
		n.message(at, std::move(rq));
	};
	ask0(++t);
	CHECK(d.transfer.asked_by().count(0) && io.snapshots == 1 && c.kv_cache().snapshot_pending());
	io.settle();
	io.forget_sent();
	n.snapshot_ready(++t, n.assignment().load_epoch(), 1, c.kv_cache().version() - 1, c.kv_cache().n_past(), { 9 });	// late: nothing
	io.settle();
	CHECK(io.sent().empty() && c.kv_cache().snapshot_pending());
	t += 10 * ns_per_ms;	// all it sent before has left its link up: the link idle
	n.snapshot_ready(t, n.assignment().load_epoch(), 1, c.kv_cache().version(), c.kv_cache().n_past(), { 9, 8 });
	// In flight: word to node 0 that Z(0, 0) is in flight, then the KV cache, behind what else this node sends
	io.settle();
	CHECK(!c.kv_cache().snapshot_pending() && d.transfer.asked_by().empty() && io.sent().size() == 2 && io.sent()[0].first == 0 &&
	      io.sent()[0].second.h.type == MsgKind::kv_cache && io.sent()[0].second.data.empty() && io.sent()[0].second.h.aux >= 1 &&
	      name_of(io.sent()[0].second.h) == (ValueName{ v_kv_cache, 0, 0, 0 }) && io.sent()[1].first == 0);
	const Msg &sn = io.sent()[1].second;
	Snapshot got;
	CHECK(sn.h.type == MsgKind::kv_cache && name_of(sn.h) == (ValueName{ v_kv_cache, 0, 0, 0 }) && unpack_snapshot(sn.data, got));
	CHECK(got.M == c.shape().M() && got.last == c.shape().last() && got.n_past == c.kv_cache().n_past() && got.blob == (std::vector<char>{ 9, 8 }));
	const std::vector<char> first_bytes = sn.data;
	// In flight: asked again while it is in flight (not yet off this node's link), it is not given again but said to
	// be in flight; once it has left, it is given again. It left when the word before it and its own bytes had, from
	// when it was snapped, the link idle
	CHECK(*d.transfer.given_to(0) == (ValueName{ v_kv_cache, 0, 0, 0 }));
	const uint64_t left = t + default_link.up_ns(io.sent()[0].second.data.size()) + default_link.up_ns(first_bytes.size());
	io.forget_sent();
	ask0(left - 1);
	io.settle();
	CHECK(d.transfer.asked_by().empty() && io.snapshots == 1 && !c.kv_cache().snapshot_pending() && io.sent().size() == 1 &&
	      io.sent()[0].second.h.type == MsgKind::kv_cache && io.sent()[0].second.data.empty());
	io.forget_sent();
	t = left;
	ask0(t);
	CHECK(d.transfer.asked_by().count(0) && io.snapshots == 2 && c.kv_cache().snapshot_pending());
	n.snapshot_ready(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), c.kv_cache().n_past(), { 9, 8 });
	io.settle();
	CHECK(!c.kv_cache().snapshot_pending() && io.sent().size() == 2 && io.sent()[0].second.h.type == MsgKind::kv_cache && io.sent()[1].second.h.type == MsgKind::kv_cache);
	// the same name and the same bytes: its pieces make one with the first's
	const ValueName z0{ v_kv_cache, 0, 0, 0 };
	CHECK(name_of(io.sent()[0].second.h) == z0 && name_of(io.sent()[1].second.h) == z0 && io.sent()[1].second.data == first_bytes);
	// the compute side lost the KV cache: as if it had none (a late word of it, nothing). In an attempt from -1 it
	// takes the empty KV cache, the attempt's start
	n.kv_cache_lost(++t, n.assignment().load_epoch(), 1, c.kv_cache().version() - 1);
	CHECK(c.kv_cache().held());
	const uint32_t g = c.kv_cache().version();
	n.kv_cache_lost(++t, n.assignment().load_epoch(), 1, g);
	CHECK(!c.kv_cache().held() && c.kv_cache().version() == g + 1 && io.logged("lost its KV cache"));
	n.tick(++t);
	CHECK(c.kv_cache().held() && c.kv_cache().done() == -1 && io.logged("starts from the empty KV cache"));
	// a checkpoint the storage could not keep is not said to be held: node 0's copy of shard 0's checkpoint at step 3,
	// pushed to this node
	auto copy = [&]() {
		Msg cp = make_msg(MsgKind::checkpoint, 1, 0, 0, 0);
		cp.h.attempt = make_attempt(1, -1);
		cp.h.src = 0;
		cp.h.to = 0;
		cp.h.step = 3;
		cp.data = { 1, 2 };
		n.message(++t, std::move(cp));
	};
	io.flash_full = true;
	copy();
	CHECK(!n.checkpoints().of(1) && io.logged("could not be kept"));
	io.flash_full = false;
	copy();
	CHECK(n.checkpoints().has(1, 0, 3));
	// the coordinator does not start a request that does not fit
	FakeIo cio;
	TestCoordinator big(layout, set, cio, 8, coordinator_start(set, 2, std::vector<int32_t>(40, 5), 2));
	big.start(1 * S);
	big.tick(1 * S);
	CHECK(cio.sent().empty() && cio.logged("does not fit"));	// it polls nobody
	TestCoordinator fits(layout, set, cio, 8, coordinator_start(set, 3, std::vector<int32_t>(39, 5), 2));
	fits.start(1 * S);
	fits.tick(1 * S);
	CHECK(!cio.sent().empty() && cio.sent()[0].second.h.type == MsgKind::poll);	// its first poll
}

// A node started at time 0 (the simulation's first instant) has started: it takes messages and is ticked
TEST(start_at_zero)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);
	n.start(0, 1, layout.stores[4]);
	n.loaded(1, n.assignment().load_epoch(), true);
	NodeRecord r;
	r.shard = 1;
	r.ready = true;
	r.version = (uint64_t)1 << 32;
	r.counter = 1;
	n.message(2, record_msg(r, 1));
	CHECK(n.directory()[1].ready && n.directory()[1].shard == 1);
	io.forget_sent();
	n.tick(ms_ns(set.poll_ms));
	CHECK(!io.sent().empty());		// its record, told to its neighbours
}
