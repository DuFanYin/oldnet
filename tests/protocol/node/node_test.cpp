// Tests of a request's life on a node (protocol/node/node.h): its shape, its end, the compute side's and the storage's answers.
#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

// The prompt's steps and the last step are part of the request: a node learns them once, and a
// snapshot from a node that does not know them (one that has just restarted and has not the request
// yet) does not take them away. Found by a random run (seed 403303): the node then numbered the
// tokens a client handed in from the wrong step.
void test_shape_learned_once()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	CHECK(n.membership().ready() && n.membership().shard() == 0);
	auto request = [&](uint64_t t, uint64_t attempt, std::vector<int32_t> have) {
		Request q;
		q.n_gen = 8;
		q.prompt.assign(20, 5);
		q.tokens = std::move(have);
		Msg m = request_msg(q, attempt, 8);
		n.message(t, std::move(m));
	};
	request(2 * S, make_attempt(1, -1), {});
	CHECK(n.requests().count(1) && n.requests().at(1).shape.has_request() && n.requests().at(1).shape.M() == 1 && n.requests().at(1).shape.last() == 7);
	// assigned to shard 1: every state goes, the request is still known
	Msg a = assign_msg(1, n.membership().version(), 8, {});
	n.message(3 * S, std::move(a));
	n.loaded(3 * S + 1, n.membership().load_epoch(), true);
	CHECK(n.membership().ready() && n.membership().shard() == 1 && io.loads == 2 && !n.requests().at(1).state.held() && n.requests().at(1).shape.M() == 1);
	// the empty state from a node of shard 1 that knows neither number
	n.message(4 * S, state_from(1, 1, make_attempt(1, -1), -1, Snapshot{ -1, -1, 0, {} }));
	CHECK(io.restores == 1 && n.requests().at(1).state.held() && n.requests().at(1).state.done() == -1);
	CHECK(n.requests().at(1).shape.M() == 1 && n.requests().at(1).shape.last() == 7);
	// the client recomputes with three tokens: they are the tokens of steps 0, 1, 2
	request(5 * S, make_attempt(2, -1), { 70, 71, 72 });
	const auto &ys = n.requests().at(1).values.tokens();
	CHECK(ys.size() == 3 && ys.count(0) && ys.at(0).token == 70 && ys.at(1).token == 71 && ys.at(2).token == 72);
	CHECK(!io.logged("WRONG"));
	// two who know and do not agree: said aloud, and the node keeps what it had
	ProtocolTest::stuck(ProtocolTest::requests(n).at(1).wait) = true;	// it would take a state now
	n.message(6 * S, state_from(1, 1, make_attempt(2, -1), 5, Snapshot{ 3, 9, 0, {} }));
	CHECK(io.logged("WRONG") && n.requests().at(1).shape.M() == 1 && n.requests().at(1).shape.last() == 7);
}

// POLL_DONE: a client's poll that says it has every token: the node lets the request go (its state, values and
// checkpoints), says nothing more of it in its record, keeps its tokens and answers a pull of one, and does
// nothing more for it (a later attempt, its ticks)
void test_request_over()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// home shard 0, of stage 0
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(20, 5);
	q.tokens = { 70, 71 };
	const uint64_t r1 = make_attempt(1, -1);
	n.message(2 * S, request_msg(q, r1, 8));
	const NodeRequest &c = n.requests().at(1);
	CHECK(c.state.held() && c.computing.on() && c.values.tokens().size() == 2 && io.jobs.size() == 1);
	Snapshot sv;
	sv.M = 1;
	sv.last = 7;
	sv.n_past = 22;
	sv.blob = std::vector<char>(8, 2);
	Msg cp = make_msg((uint16_t)K_CHECKPOINT, 1, 0, 0, 0);
	cp.h.attempt = r1;
	cp.h.src = 0;
	cp.h.to = 0;
	cp.h.step = 2;
	cp.data = pack_snapshot(sv);
	n.message(2 * S + 1, std::move(cp));
	CHECK(io.flash.size() == 1 && n.checkpoints().of(1));
	auto poll = [&](uint64_t t, uint16_t flags) {
		Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		m.h.attempt = r1;
		m.h.src = 8;
		m.h.step = 1;
		m.h.pos = -1;
		m.h.flags = flags;
		io.out.clear();
		n.message(t, std::move(m));
	};
	NodeRecord rec;
	std::vector<ValueName> names;
	poll(3 * S, 0);
	CHECK(!c.over && io.out.size() == 1 && read_record(io.out[0].second, rec, names) && rec.requests.size() == 1);
	poll(4 * S, POLL_DONE);
	CHECK(c.over && !c.state.held() && !c.computing.on() && (c.values.size() == 0) && c.values.tokens().size() == 2);
	CHECK(!n.checkpoints().of(1) && io.drops == 1 && io.logged("request 1 is over"));
	// its record says it is over, nothing else of it (told on: Drop)
	CHECK(io.out.size() == 1 && read_record(io.out[0].second, rec, names) && rec.requests.size() == 1 && rec.requests[0].over &&
	      rec.checkpoints.empty());
	// nothing more is done for it: a later attempt, a checkpoint, a value, a state given are not taken; its ticks
	// ask nobody for anything (a node without its state asks for one: state transfer)
	const size_t jobs = io.jobs.size();
	io.out.clear();
	n.message(5 * S, request_msg(q, make_attempt(2, -1), 8));
	CHECK(c.attempt == r1 && !c.state.held() && io.jobs.size() == jobs);
	Msg cp2 = make_msg((uint16_t)K_CHECKPOINT, 1, 0, 0, 0);
	cp2.h.attempt = r1;
	cp2.h.src = 0;
	cp2.h.to = 0;
	cp2.h.step = 2;
	cp2.data = pack_snapshot(sv);
	n.message(5 * S + 1, std::move(cp2));
	CHECK(!n.checkpoints().of(1) && io.flash.empty());
	Msg v = make_msg((uint16_t)K_VALUE, 1, 0, 3, 1);
	name_value(v.h, ValueName{ V_PARTIAL, 0, 1, 3 });
	v.h.attempt = r1;
	v.h.src = 5;
	v.data = std::vector<char>(8, 1);
	n.message(5 * S + 2, std::move(v));
	CHECK((c.values.size() == 0));
	sv.n_past = 23;
	n.message(5 * S + 3, state_from(0, 0, r1, 3, sv));
	CHECK(!c.state.held());
	NodeRecord r0;	// node 0, ready on shard 0: a node to ask for the state
	r0.shard = 0;
	r0.ready = true;
	r0.version = 1u << 20;
	n.message(5 * S + 4, record_msg(r0, 0));
	bool has0 = false;
	for (int x : n.directory().holders(0))
		has0 = has0 || x == 0;
	CHECK(has0);
	n.tick(6 * S);
	n.tick(7 * S);
	n.tick(9 * S);
	int asked = 0;
	for (const auto &[to, m] : io.out)
		asked += m.h.req_id == 1 && m.h.type != K_RECORD;
	CHECK(io.jobs.size() == jobs && !c.state.held() && c.over && asked == 0);
	// a pull of a token it keeps is answered
	Msg pm = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
	pm.h.attempt = r1;
	pm.h.src = 8;
	const int32_t first = c.values.tokens().begin()->first;
	pm.data = ask_data({ ValueName{ V_TOKEN, 0, 0, first } });
	io.out.clear();
	n.message(10 * S, std::move(pm));
	CHECK(io.out.size() == 1 && io.out[0].first == 8 && name_of(io.out[0].second.h) == (ValueName{ V_TOKEN, 0, 0, first }));
	CHECK(!io.logged("WRONG"));
}

// The compute side's and the storage's answers (io.h): a sum that cannot be made, a state the
// compute side lost, late answers, a checkpoint not kept; the whole state given to a node of the shard; a
// request too long for the nodes' memory.
void test_contract()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	set.n_ctx = 40;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// shard 0: stage 0, with shard 1; node 0 is on shard 0 too
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	uint64_t t = 2 * S;
	auto request = [&](int m, int n_gen) {
		Request q;
		q.n_gen = n_gen;
		q.prompt.assign(m, 5);
		Msg rq = request_msg(q, make_attempt(1, -1), 8);
		n.message(++t, std::move(rq));
	};
	// 36 prompt tokens and 6 to generate need 41 positions: not taken, said once
	request(36, 6);
	request(36, 6);
	CHECK(n.requests().count(1) && !n.requests().at(1).shape.has_request() && n.requests().at(1).shape.too_long() && io.jobs.empty());
	int said = 0;
	for (const std::string &l : io.lines)
		said += l.find("do not fit") != std::string::npos;
	CHECK(said == 1);
	ProtocolTest::requests(n).erase(1);
	request(36, 5);		// 40: taken
	NodeRequest &c = ProtocolTest::requests(n).at(1);
	CHECK(c.shape.has_request() && c.computing.on() && c.computing.step() == 0);
	auto value = [&](ValueName nm, std::vector<char> d) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, nm.step, 1);
		name_value(m.h, nm);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	const ValueName mine{ V_PARTIAL, 0, 0, 0 }, other{ V_PARTIAL, 0, 1, 0 };
	// partial sums that do not add up (of two sizes): said, the other shard's goes and is waited for again, its own
	// stays; none given to the compute side
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3 });
	value(other, { 4, 4 });
	CHECK(io.logged("do not add up") && io.adds.empty() && c.computing.allreduce() == 0 && c.values.has(mine) && !c.values.has(other));
	CHECK(c.values.at(mine).data == std::vector<char>{ 3 });
	CHECK(c.wait.values() == std::vector<ValueName>{ other });
	value(other, { 4 });
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 1 && io.sums[0][0] == 7 && c.computing.allreduce() == -1);
	// a sum given back again, or of the state before: nothing changes
	io.adds.back().sum = { 9 };
	io.to_give = { io.adds.back() };
	io.give_sums(n, ++t);
	io.adds.back().state_version--;
	io.adds.back().allreduce = 1;
	io.to_give = { io.adds.back() };
	io.give_sums(n, ++t);
	const ValueName s0{ V_SUM, 0, 0, 0 };	// kept with its own partial sum (until the next all-reduce's sum)
	CHECK(c.computing.allreduces_done() == 1 && c.values.size() == 2 && c.values.has(s0) && c.values.at(s0).data[0] == 7 && c.values.has(mine));
	// late answers: of the state before (state version), of the shard before (load epoch)
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version() - 1, 0, 1, { 1 });
	n.partial_out(++t, n.membership().load_epoch() - 1, 1, c.state.version(), 0, 1, { 1 });
	CHECK(c.computing.allreduce() == -1 && c.values.size() == 2);
	StepResult d;
	d.hidden = { 1 };
	n.done(++t, n.membership().load_epoch(), 1, c.state.version() - 1, 0, StepResult(d));
	n.done(++t, n.membership().load_epoch() - 1, 1, c.state.version(), 0, StepResult(d));
	CHECK(c.computing.on() && c.state.done() == -1);
	n.done(++t, n.membership().load_epoch(), 1, c.state.version(), 0, StepResult(d));
	CHECK(c.state.done() == 0 && !c.computing.on());	// step 1's input is step 0's token, from the last stage
	n.loaded(++t, n.membership().load_epoch() - 1, false);	// a shard load long replaced: nothing
	CHECK(n.membership().ready() && n.membership().shard() == 0);
	// the whole state asked for by node 0 of its shard: taken between steps, given as a checkpoint is
	auto ask0 = [&](uint64_t at) {
		Msg rq = make_msg((uint16_t)K_STATE_REQ, 1, (uint32_t)NO_STATE, 0, 0);
		rq.h.attempt = make_attempt(1, -1);
		rq.h.src = 0;
		rq.h.from = 0;
		n.message(at, std::move(rq));
	};
	ask0(++t);
	CHECK(c.transfer.asked_by().count(0) && io.snapshots == 1 && c.state.snapshot_pending());
	io.out.clear();
	n.snapshot_ready(++t, n.membership().load_epoch(), 1, c.state.version() - 1, c.state.n_past(), { 9 });	// late: nothing
	CHECK(io.out.empty() && c.state.snapshot_pending());
	n.snapshot_ready(++t, n.membership().load_epoch(), 1, c.state.version(), c.state.n_past(), { 9, 8 });
	// On its way: word to node 0 that Z(0, 0) is on its way, at once; the state behind what else this node sent before
	CHECK(!c.state.snapshot_pending() && c.transfer.asked_by().empty() && io.out.size() == 1 && io.out[0].first == 0 &&
	      io.out[0].second.h.type == K_STATE && io.out[0].second.data.empty() && io.out[0].second.h.aux >= 1 &&
	      name_of(io.out[0].second.h) == (ValueName{ V_STATE, 0, 0, 0 }) && n.transport().up.queued().size() == 1);
	for (int i = 0; i < 4 && !n.transport().up.queued().empty(); i++)
		n.woken(io.wakes.back());
	CHECK(io.out.size() == 2 && io.out[1].first == 0 && n.transport().up.queued().empty());
	const Msg &sn = io.out[1].second;
	Snapshot got;
	CHECK(sn.h.type == K_STATE && name_of(sn.h) == (ValueName{ V_STATE, 0, 0, 0 }) && unpack_snapshot(sn.data, got));
	CHECK(got.M == c.shape.M() && got.last == c.shape.last() && got.n_past == c.state.n_past() && got.blob == (std::vector<char>{ 9, 8 }));
	// On its way: asked again while it is on its way (not yet off this node's link), it is not given again but said to
	// be on its way; once it has left, it is given again
	const BulkId g0{ 1, ValueName{ V_STATE, 0, 0, 0 }, 0 };
	CHECK(c.transfer.given().at(0) == std::get<1>(g0) && n.serving().given_coming(g0));
	const uint64_t left = n.transport().up.going_of(g0)->until;
	io.out.clear();
	ask0(left - 1);
	CHECK(c.transfer.asked_by().empty() && io.snapshots == 1 && !c.state.snapshot_pending() && io.out.size() == 1 &&
	      io.out[0].second.h.type == K_STATE && io.out[0].second.data.empty());
	io.out.clear();
	t = left;
	ask0(t);
	CHECK(c.transfer.asked_by().count(0) && io.snapshots == 2 && c.state.snapshot_pending());
	n.snapshot_ready(++t, n.membership().load_epoch(), 1, c.state.version(), c.state.n_past(), { 9, 8 });
	for (int i = 0; i < 4 && !n.transport().up.queued().empty(); i++)
		n.woken(io.wakes.back());
	CHECK(!c.state.snapshot_pending() && io.out.size() == 2 && io.out[0].second.h.type == K_STATE && io.out[1].second.h.type == K_STATE);
	// the same name and the same bytes: its pieces make one with the first's
	CHECK(name_of(io.out[0].second.h) == std::get<1>(g0) && name_of(io.out[1].second.h) == std::get<1>(g0) &&
	      n.transport().up.bytes(1, std::get<1>(g0)));
	// the compute side lost the state: as if it had none (a late word of it, nothing). In an attempt from -1 it
	// takes the empty state, the attempt's start
	n.lost(++t, n.membership().load_epoch(), 1, c.state.version() - 1);
	CHECK(c.state.held());
	const uint32_t g = c.state.version();
	n.lost(++t, n.membership().load_epoch(), 1, g);
	CHECK(!c.state.held() && c.state.version() == g + 1 && io.logged("lost its state"));
	n.tick(++t);
	CHECK(c.state.held() && c.state.done() == -1 && io.logged("starts from the empty state"));
	// a checkpoint the storage could not keep is not said to be held
	io.flash_full = true;
	ProtocolTest::checkpoints(n).keep(1, 0, 3, { 1, 2 });
	CHECK(!n.checkpoints().of(1) && io.logged("could not be kept"));
	io.flash_full = false;
	ProtocolTest::checkpoints(n).keep(1, 0, 3, { 1, 2 });
	CHECK(n.checkpoints().holds(1, 0, 3));
	// the client does not start a request that does not fit
	FakeIo cio;
	Client big(lay, set, cio, 8, client_start(set, 2, std::vector<int32_t>(40, 5), 2));
	big.start(1 * S);
	CHECK(!big.on() && cio.logged("does not fit"));
	Client fits(lay, set, cio, 8, client_start(set, 3, std::vector<int32_t>(39, 5), 2));
	fits.start(1 * S);
	CHECK(fits.on());
}

// A node started at time 0 (the simulation's first instant) has started: it takes messages and is ticked
void test_start_at_zero()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);
	n.start(0, 1, lay.stores[4]);
	n.loaded(1, n.membership().load_epoch(), true);
	NodeRecord r;
	r.shard = 1;
	r.ready = true;
	r.version = (uint64_t)1 << 32;
	r.counter = 1;
	n.message(2, record_msg(r, 1));
	CHECK(n.directory()[1].ready && n.directory()[1].shard == 1);
	io.out.clear();
	n.tick(ms_ns(set.poll_ms));
	CHECK(!io.out.empty());		// its record, told to its neighbours
}
