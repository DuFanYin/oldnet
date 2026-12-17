// The protocol's tests (main.cpp): a node on given messages: the six things it does (node.h), its side of an
// assignment, the compute side's and the storage's answers.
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
	auto request = [&](uint64_t t, std::vector<int32_t> have) {
		Request q;
		q.n_gen = 8;
		q.prompt.assign(20, 5);
		q.tokens = std::move(have);
		start_request(n, t, q);
	};
	request(2 * S, {});
	CHECK(n.requests().count(1) && n.requests().at(1).shape.has_request() && n.requests().at(1).shape.M() == 1 && n.requests().at(1).shape.last() == 7);
	// assigned to shard 1: every state goes, the request is still known
	Msg a = assign_msg(1, n.membership().version(), 8, {});
	n.message(3 * S, std::move(a));
	n.loaded(3 * S + 1, n.membership().load_epoch(), true);
	CHECK(n.membership().ready() && n.membership().shard() == 1 && io.loads == 2 && !n.requests().at(1).state.held() && n.requests().at(1).shape.M() == 1);
	// node 1, on shard 1, holds the state after step 0 (its record says): this node takes it, from a node that knows
	// neither number
	NodeRecord one;
	one.shard = 1;
	one.ready = true;
	one.version = 1u << 20;
	one.counter = 1;
	one.requests = { RequestStatus{ 1, 0 } };
	n.message(4 * S, record_msg(one, 1));
	n.message(4 * S + 1, state_from(1, 1, make_attempt(1, -1), 0, Snapshot{ -1, -1, 1, { { 0, 70 } }, {}, {} }));
	CHECK(io.restores == 1 && n.requests().at(1).state.held() && n.requests().at(1).state.done() == 0);
	CHECK(n.requests().at(1).shape.M() == 1 && n.requests().at(1).shape.last() == 7);
	// the request again, with three tokens: they are the tokens of steps 0, 1, 2
	request(5 * S, { 70, 71, 72 });
	const auto &ys = n.requests().at(1).kept.tokens();
	CHECK(ys.size() == 3 && ys.count(0) && ys.at(0).token == 70 && ys.at(1).token == 71 && ys.at(2).token == 72);
	CHECK(!io.logged("WRONG"));
	// two who know and do not agree: said aloud, and the node keeps what it had. Its state lost, node 1's record says
	// step 5: it would take node 1's state now
	ProtocolTest::drop_state(n, ProtocolTest::requests(n).at(1));
	one.counter++;
	one.requests = { RequestStatus{ 1, 5 } };
	n.message(6 * S, record_msg(one, 1));
	n.message(6 * S + 1, state_from(1, 1, make_attempt(1, -1), 5, Snapshot{ 3, 9, 0, {}, {}, {} }));
	CHECK(io.logged("WRONG") && n.requests().at(1).shape.M() == 1 && n.requests().at(1).shape.last() == 7);
}

// Assign, the node's side: a node that holds a state leaves its shard only for a node that is farther on than it is
// now: a later state; as far and a lower number.
void test_leaves_for_farther()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// home shard 0
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(20, 5);
	start_request(n, 2 * S, q);
	CHECK(n.membership().ready() && n.membership().shard() == 0 && n.requests().at(1).state.held() && n.requests().at(1).state.done() == -1);
	uint64_t t = 3 * S;
	auto assign_ = [&](std::vector<StayingNode> keep) {
		Msg a = assign_msg(1, n.membership().version(), 8, keep);
		n.message(++t, std::move(a));
	};
	assign_({});				// nobody is said to stay
	CHECK(n.membership().shard() == 0 && n.counts().refused == 1);
	assign_({ { 1, 7, -1 } });		// as far, a higher number
	CHECK(n.membership().shard() == 0 && n.counts().refused == 2);
	assign_({ { 1, 4, 30 } });		// itself
	CHECK(n.membership().shard() == 0 && n.counts().refused == 3);
	assign_({ { 7, 0, 30 } });		// another request's
	CHECK(n.membership().shard() == 0 && n.counts().refused == 4);
	assign_({ { 1, 7, 0 } });		// farther on
	CHECK(n.membership().shard() == 1 && n.counts().refused == 4 && !n.requests().at(1).state.held());
	// as far and a lower number
	for (const StayingNode &k : { StayingNode{ 1, 0, -1 } }) {
		FakeIo io2;
		Node m(lay, default_link, set, 4, io2, io2);
		m.start(1 * S, 1, lay.stores[4]);
		m.loaded(1 * S + 1, m.membership().load_epoch(), true);
		start_request(m, 2 * S, q);
		Msg a = assign_msg(1, m.membership().version(), 8, { k });
		m.message(3 * S, std::move(a));
		CHECK(m.membership().shard() == 1 && m.counts().refused == 0);
	}
}

// Assign's one order (farther, msg.h), the client's side and the node's on the same records: of a shard's nodes with a
// state the client keeps the one farthest on and may move the others (Assignments::movable); each node it
// moves takes the assignment, and the one it keeps takes none that names another of them as the one that stays.
// Shard 0's four nodes, their states at every way of steps -1, 0 and 1.
void test_farther_alike()
{
	Layout lay = ring_layout(2, 2, 16, 2, 0);
	Settings set = settings_for_tests();
	const std::vector<int> on = { 0, 4, 8, 12 };	// shard 0's nodes
	Request q;
	q.n_gen = 8;
	q.prompt.assign(20, 5);
	for (int code = 0; code < 81; code++) {
		std::map<int, int32_t> done;		// by node: its last step done
		for (int i = 0, k = code; i < 4; i++, k /= 3)
			done[on[i]] = k % 3 - 1;
		// the client: its view, and the picture it makes
		Cap net;
		Client cl(lay, set, net, lay.N, client_start(set, 1, q.prompt, q.n_gen));
		std::map<int, ViewEntry> answers;
		View fresh(cl.nodes(), cl.now());
		for (int n : on) {
			answers[n].rec.shard = 0;
			answers[n].rec.ready = true;
			answers[n].rec.requests = { RequestStatus{ 1, done[n] } };
			fresh.add(n, answers[n]);
		}
		const ShardSummary pic(lay, set, 1, fresh);	// shard 0's four nodes ready, each with a state
		const std::vector<Assignments::Move> moves = cl.assignments().movable(1, pic, cl.simulation.blind);
		CHECK(moves.size() == 3);
		int stays = -1;
		for (int n : on)
			if (std::none_of(moves.begin(), moves.end(), [n](const Assignments::Move &mv) { return mv.node == n; }))
				stays = n;
		// a node of shard 0, ready, with request 1's state where its record said
		auto as_said = [&](Node &x) {
			x.start(1 * S, 1, lay.stores[x.id]);
			x.loaded(1 * S + 1, x.membership().load_epoch(), true);
			start_request(x, 2 * S, q);
			ProtocolTest::done(ProtocolTest::requests(x).at(1).state) = done[x.id];
		};
		for (const Assignments::Move &mv : moves) {
			FakeIo io;
			Node x(lay, default_link, set, mv.node, io, io);
			as_said(x);
			x.message(3 * S, assign_msg(1, x.membership().version(), lay.N, mv.keep));
			CHECK(x.membership().shard() == 1);
		}
		FakeIo io;
		Node x(lay, default_link, set, stays, io, io);
		as_said(x);
		for (int n : on)
			if (n != stays) {
				x.message(3 * S + n, assign_msg(1, x.membership().version(), lay.N, { StayingNode{ 1, n, done[n] } }));
				CHECK(x.membership().shard() == 0);
			}
	}
}

// State transfer's second hint: a node that has waited a poll period while a node of its shard is
// farther on asks for that node's state and takes it; it keeps its own state all along.
void test_takes_farther_state()
{
	Layout lay = ring_layout(3, 2, 12, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(lay, default_link, set, 8, io, io);	// shard 2 (stage 1 of three), with node 2
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	start_request(n, 2 * S, q);
	const NodeRequest &c = n.requests().at(1);
	CHECK(c.state.held() && c.state.done() == -1 && usable(n, c));	// it waits for stage 0's hidden state of step 0
	uint32_t counter = 0;
	auto told = [&](uint64_t t, int32_t done) {
		NodeRecord r;
		r.shard = 2;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, done } };
		Msg m = record_msg(r, 2);
		n.message(t, std::move(m));
	};
	auto asked = [&]() {
		int k = 0;
		for (const auto &[to, m] : io.out)
			k += m.h.type == K_STATE_REQ && to == 2;
		io.out.clear();
		return k;
	};
	n.tick(2 * S + 50 * MS);		// from here it waits
	told(2 * S + 100 * MS, 3);		// node 2 has done step 3, and this node has not waited long
	n.tick(2 * S + 900 * MS);
	CHECK(asked() == 0 && !c.lags(n.membership().facts()));
	told(3 * S + 100 * MS, -1);		// it has waited a poll period, and node 2 is only as far
	n.tick(3 * S + 200 * MS);
	CHECK(asked() == 0 && !c.lags(n.membership().facts()));
	told(3 * S + 300 * MS, 3);
	n.tick(3 * S + 400 * MS);
	CHECK(asked() == 1 && c.lags(n.membership().facts()) && usable(n, c));
	n.message(3 * S + 500 * MS, state_from(2, 2, make_attempt(1, -1), 3, Snapshot{ 1, 7, 0, {}, {}, {} }));
	CHECK(io.restores == 1 && c.state.done() == 3 && usable(n, c) && io.logged("one less far"));
	CHECK(!io.logged("WRONG"));
}

// A node that takes a whole state begins to catch up and tells its neighbours its record at once, which says what it
// holds once the state is in place: the state at that step, catching up; and the other node of its shard pushes in
// its place. Node 4 (shard 4, the last stage of three, with node 10), its state lost, takes node 10's state after step 3.
void test_record_after_state()
{
	Layout lay = ring_layout(3, 2, 12, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	CHECK(n.membership().shard() == 4 && lay.last_stage(4));
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	start_request(n, 2 * S, q);
	NodeRecord r;
	r.shard = 4;
	r.ready = true;
	r.version = 1u << 20;
	r.counter = 1;
	r.requests = { RequestStatus{ 1, -1 } };
	n.message(2 * S + 1, record_msg(r, 10));	// node 10, level with it: this node, the lower-numbered, pushes
	NodeRequest &c = ProtocolTest::requests(n).at(1);
	CHECK(c.state.held() && pushes_by_record(n, c) && !pushes_by_record(n, c, 10, false));
	ProtocolTest::drop_state(n, c);	// its state lost (a fault)
	r.counter++;
	r.requests = { RequestStatus{ 1, 3 } };
	n.message(2 * S + 2, record_msg(r, 10));	// node 10 has done step 3: its state is the one to take
	CHECK(!c.state.held() && c.recovery.state_source().kind == StateSource::STATE_TRANSFER && c.recovery.state_source().step == 3);
	io.out.clear();
	n.message(3 * S, state_from(10, 4, make_attempt(1, -1), 3, Snapshot{ 1, 7, 4, { { 0, 70 }, { 1, 71 }, { 2, 72 }, { 3, 73 } }, {}, {} }));
	CHECK(io.restores == 1 && c.state.done() == 3 && io.logged("(had none)"));
	CHECK(c.kept.token_of(3) == 73 && !pushes_by_record(n, c) && pushes_by_record(n, c, 10, false));
	const std::vector<RequestStatus> told = told_status(io, 10);
	CHECK(told.size() == 1 && n.counts().catch_ups == 1);
	CHECK(!told.empty() && told[0].done == 3 && told[0].catching);
}

// The whole state is asked of the nodes of the shard as a checkpoint is of its holders: one more each time (one whose
// record says it has a state of use first), those asked before again, twice as long after the last, up to a poll
// period; taking one, it starts over. Node 8 on shard 0, with nodes 0 and 4.
void test_state_asked_one_at_a_time()
{
	Layout lay = ring_layout(2, 2, 12, 2, 0);
	Settings set = settings_for_tests();
	set.empty_checkpoint = false;
	FakeIo io;
	Node n(lay, default_link, set, 8, io, io);
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	CHECK(n.membership().shard() == 0);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	start_request(n, 2 * S, q);
	NodeRequest &c = ProtocolTest::requests(n).at(1);
	uint32_t counter = 0;
	auto told = [&](uint64_t t, int x, int32_t done, bool usable) {
		NodeRecord r;
		r.shard = 0;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, usable ? done : NO_STATE } };
		n.message(t, record_msg(r, x));
	};
	told(2 * S + 10 * MS, 0, -1, false);
	told(2 * S + 20 * MS, 4, 3, true);	// node 4 has a state, node 0 none
	n.lost(2 * S + 30 * MS, n.membership().load_epoch(), 1, c.state.version());
	CHECK(!c.state.held());
	auto asked = [&]() {
		std::set<int> to;
		for (const auto &[x, m] : io.out)
			if (m.h.type == K_STATE_REQ)
				to.insert(x);
		io.out.clear();
		return to;
	};
	io.out.clear();
	const uint64_t t0 = 2 * S + 100 * MS;
	n.tick(t0);
	CHECK(asked() == std::set<int>{ 4 });
	n.tick(t0 + 499 * MS);
	CHECK(asked().empty());
	n.tick(t0 + 500 * MS);
	CHECK(asked() == (std::set<int>{ 0, 4 }));
	n.tick(t0 + 1499 * MS);
	CHECK(asked().empty());
	n.tick(t0 + 1500 * MS);
	CHECK(asked() == (std::set<int>{ 0, 4 }));
	n.message(t0 + 1600 * MS, state_from(4, 0, make_attempt(1, -1), 3, Snapshot{ 1, 7, 0, {}, {}, {} }));
	CHECK(c.state.held() && c.state.done() == 3 && c.transfer.tried().empty() && c.transfer.gap() == 0);
	CHECK(!io.logged("WRONG"));
}

// The whole state goes as a checkpoint goes (On its way): word from its giver that it is on its way holds the asker's
// asks to the shard's other nodes until then; its pieces are put together of the giver's copy, what is lost of them
// pulled by piece from the giver; whole, it is taken with the values it carries (transfer_values, on here), which the
// node then gives when pulled as their maker would. Node 8 on shard 0, with nodes 0 and 4.
void test_state_in_pieces()
{
	Layout lay = ring_layout(2, 2, 12, 2, 0);
	Settings set = settings_for_tests();
	set.empty_checkpoint = false;
	set.transfer_values = true;
	FakeIo io;
	Node n(lay, default_link, set, 8, io, io);
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	start_request(n, 2 * S, q);
	const NodeRequest &c = n.requests().at(1);
	uint32_t counter = 0;
	auto told = [&](uint64_t t, int x, int32_t done, bool usable) {
		NodeRecord r;
		r.shard = 0;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, usable ? done : NO_STATE } };
		n.message(t, record_msg(r, x));
	};
	told(2 * S + 10 * MS, 0, -1, false);
	told(2 * S + 20 * MS, 4, 3, true);
	n.lost(2 * S + 30 * MS, n.membership().load_epoch(), 1, c.state.version());
	CHECK(!c.state.held());
	auto asked = [&]() {
		std::set<int> to;
		for (const auto &[x, m] : io.out)
			if (m.h.type == K_STATE_REQ)
				to.insert(x);
		return to;
	};
	io.out.clear();
	uint64_t t = 2 * S + 100 * MS;
	n.tick(t);
	CHECK(asked() == std::set<int>{ 4 });
	// node 4: on its way, for 3 s more by its link (and quiet_ms): node 0 is not asked meanwhile
	Msg w = state_from(4, 0, make_attempt(1, -1), 3, Snapshot{}, 1);
	w.data.clear();
	w.h.aux = 3001;
	n.message(t + 10 * MS, std::move(w));
	CHECK(c.transfer.coming_from() == 4 && c.transfer.coming_step() == 3 && c.state_coming(n.membership().facts()));
	io.out.clear();
	for (uint64_t d : { 500, 1500, 2500 })
		n.tick(t + d * MS);
	CHECK(asked().empty());
	// its pieces, three of a datagram: the second lost, known so once the third came (the giver sends in order),
	// and pulled at once by piece from node 4 alone
	Snapshot st{ 1, 7, 4, { { 0, 70 } }, { SnapshotValue{ ValueName{ V_PARTIAL, 0, 0, 3 }, 3, 1, true, false, { 1, 2, 3 } } },
		     std::vector<char>(2 * default_link.datagram_max + 10, 7) };
	std::vector<Msg> ps = pieces_of(state_from(4, 0, make_attempt(1, -1), 3, st, 1), (size_t)default_link.datagram_max);
	CHECK(ps.size() == 3);
	const ValueName z1{ V_STATE, 0, 0, 3, 0, 1 }, z2{ V_STATE, 0, 0, 3, 0, 2 };
	t += 2600 * MS;
	n.message(t, Msg(ps[0]));
	n.message(t + MS, Msg(ps[2]));
	CHECK(!c.state.held() && c.incoming.has(z1) && c.state_coming(n.membership().facts()));
	int pulled = 0, others = 0;
	for (const auto &[x, m] : io.out) {
		std::vector<PullItem> ws;
		if (m.h.type != K_PULL || !unpack_wants(m.data, ws))
			continue;
		const bool it = ws.size() == 1 && ws[0].name == z1 && ws[0].how == WANT_THESE && ws[0].wants(1) &&
				!ws[0].wants(0) && !ws[0].wants(2);
		pulled += x == 4 && it;
		others += x != 4 && it;
	}
	CHECK(pulled == 1 && others == 0);
	// node 4 says it is on its way (the pull's answer, NAME_COMING): waited for
	NodeRecord r4;
	r4.shard = 0;
	r4.ready = true;
	r4.version = 1u << 20;
	r4.counter = ++counter;
	r4.requests = { RequestStatus{ 1, 3 } };
	Msg no = record_msg(r4, 4, REC_NO);
	no.h.req_id = 1;
	no.h.attempt = make_attempt(1, -1);
	no.h.aux = 101;
	no.data = pack_record(r4, { ValueName{ (uint8_t)(V_STATE | NAME_COMING), 0, 0, 3, 0, 1 } });
	n.message(t + 2 * MS, std::move(no));
	CHECK(c.wait.reply(z1, 4) == COMING);
	// node 4's next copy of the step, packed for another node's ask with a token more (8 bytes longer): its pieces
	// are a value of their own, never put together with the first copy's (whose second piece they would have
	// stood for, the state then 8 bytes off)
	Snapshot st2 = st;
	st2.tokens.push_back({ 1, 71 });
	const std::vector<Msg> ps2 = pieces_of(state_from(4, 0, make_attempt(1, -1), 3, st2, 2), (size_t)default_link.datagram_max);
	CHECK(ps2.size() == 3);
	n.message(t + 3 * MS, Msg(ps2[1]));
	n.message(t + 4 * MS, Msg(ps2[2]));
	CHECK(!c.state.held() && c.incoming.has(z1) && c.incoming.has(z2) && io.restores == 0);
	// whole: taken, with its token and its value, the attempt's tokens as the giver had them
	n.message(t + 50 * MS, Msg(ps[1]));
	CHECK(c.state.held() && c.state.done() == 3 && c.state.n_past() == 4 && io.restores == 1 && !c.incoming.has(z1));
	CHECK(io.blobs.size() == 1 && io.blobs[0] == st.blob && !c.kept.tokens().count(1));
	CHECK(c.kept.tokens().count(0) && c.kept.tokens().at(0).token == 70 && c.transfer.coming_from() < 0 && !c.state_coming(n.membership().facts()));
	const ValueName a3{ V_PARTIAL, 0, 0, 3 };
	CHECK(c.kept.has(a3) && c.kept.at(a3).mine && c.kept.at(a3).data == (std::vector<char>{ 1, 2, 3 }));
	// pulled by node 5 (shard 1, its stage's other shard), as its maker would give it
	io.out.clear();
	Msg pl = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
	pl.h.attempt = make_attempt(1, -1);
	pl.h.src = 5;
	pl.data = pack_names({ a3 });
	n.message(t + 60 * MS, std::move(pl));
	int gave = 0;
	for (const auto &[x, m] : io.out)
		gave += x == 5 && m.h.type == K_VALUE && value_name(m.h) == a3 && m.data == (std::vector<char>{ 1, 2, 3 });
	CHECK(gave == 1);
	// a state of a step not farther on than its own goes, what came of it too
	ps = pieces_of(state_from(0, 0, make_attempt(1, -1), 2, st), (size_t)default_link.datagram_max);
	n.message(t + 70 * MS, Msg(ps[0]));
	CHECK(!c.incoming.has(ValueName{ V_STATE, 0, 0, 2 }) && c.state.done() == 3 && io.restores == 1);
	CHECK(!io.logged("WRONG"));
}

// On its way for the whole state on the giving side: behind everything else on its giver's link, its asker told at once
// that it is on its way and until when; unasked, its first pieces only (a millisecond of the link), the rest asked by
// piece at its taker's pace and sent from its bytes, whatever is on its way still; once those are gone, it is not
// here. Node 4 on shard 0.
void test_state_paced()
{
	Layout lay = ring_layout(2, 2, 12, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	start_request(n, 2 * S, q);
	NodeRequest &c = ProtocolTest::requests(n).at(1);
	CHECK(c.state.held() && usable(n, c) && c.computing.on());
	ProtocolTest::on(c.computing) = false;	// between steps (how it got there is not what this test is about)
	uint64_t t = 3 * S;
	auto ask = [&](uint64_t at, int x, int32_t has) {
		Msg rq = make_msg((uint16_t)K_STATE_REQ, 1, (uint32_t)has, 0, 0);
		rq.h.attempt = make_attempt(1, -1);
		rq.h.src = x;
		rq.h.from = 0;
		n.message(at, std::move(rq));
	};
	// its link up busy for 200 ms more, as it reckons (what it sent before)
	ProtocolTest::transport(n).up.set_free_at(t + 200 * MS);
	ProtocolTest::done(c.state) = 2;
	ask(t, 8, NO_STATE);
	CHECK(io.snapshots == 1);
	io.out.clear();
	const std::vector<char> blob(30 * default_link.datagram_max, 5);
	n.snapshot_ready(t + MS, n.membership().load_epoch(), 1, c.state.version(), c.state.n_past(), std::vector<char>(blob));
	const ValueName z{ V_STATE, 0, 0, 2, 0, 1 };
	const BulkId g{ 1, z, 8 };
	const int b = n.link.burst_pieces(), total = (int)pieces_in(n.transport().up.bytes(1, z)->size(), default_link.datagram_max);
	// nothing of it yet: word to node 8 that it is on its way, until its first pieces have left the link (as many as
	// a millisecond of it takes: node 8 asks the rest at its own pace)
	int pieces = 0, word = 0;
	for (const auto &[x, m] : io.out) {
		pieces += m.h.type == K_STATE && !m.data.empty();
		word += x == 8 && m.h.type == K_STATE && m.data.empty() && value_name(m.h) == z &&
			(uint64_t)(m.h.aux - 1) * MS + MS > n.checkpoints().given_until(g) - (t + MS) && n.checkpoints().given_until(g) > t + 200 * MS;
	}
	CHECK(pieces == 0 && word == 1 && b > 1 && total > b && n.transport().up.queued().size() == (size_t)b && n.checkpoints().given_coming(g) && !io.wakes.empty());
	// asked again meanwhile: not snapped again, said to be on its way
	io.out.clear();
	ask(t + 2 * MS, 8, NO_STATE);
	CHECK(io.snapshots == 1 && io.out.size() == 1 && io.out[0].second.data.empty());
	// the link free: its first pieces go, in order
	io.out.clear();
	for (int i = 0; i < b && !n.transport().up.queued().empty(); i++)
		n.woken(std::max(io.wakes.back(), t + 200 * MS));
	auto sent = [&] {
		std::vector<int> idx;
		for (const auto &[x, m] : io.out)
			if (x == 8 && m.h.type == K_STATE && !m.data.empty() && (int)(m.h.part >> 16) == total)
				idx.push_back((int)(m.h.part & 0xffff));
		return idx;
	};
	std::vector<int> first;
	for (int i = 0; i < b; i++)
		first.push_back(i);
	CHECK(sent() == first && n.transport().up.queued().empty());
	// the rest at node 8's pace: pieces pulled by piece go, from its bytes, behind what is on its way, whatever is
	// (a window, and one of those before lost), nothing said
	auto pull = [&](uint64_t at, const std::vector<int> &want) {
		PullItem wnt;
		wnt.name = z;
		wnt.how = WANT_THESE;
		wnt.count = (uint16_t)total;
		wnt.first = (uint16_t)want.front();
		wnt.pieces.assign((size_t)(want.back() - want.front()) / 8 + 1, 0);
		for (int i : want)
			wnt.pieces[(size_t)(i - want.front()) / 8] |= (uint8_t)(1u << ((i - want.front()) % 8));
		Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 8;
		m.data = pack_wants({ wnt });
		n.message(at, std::move(m));
	};
	auto said = [&](uint8_t bits) {
		int k = 0;
		for (const auto &[x, m] : io.out) {
			NodeRecord r;
			std::vector<ValueName> v;
			k += x == 8 && m.h.type == K_RECORD && why_of(m) == REC_NO && unpack_record(m.data, r, v) && v.size() == 1 &&
			     v[0] == (ValueName{ (uint8_t)(V_STATE | bits), 0, 0, 2, 0, 1 });
		}
		return k;
	};
	const uint64_t left = n.transport().up.going_of(g)->until;
	io.out.clear();
	const std::vector<int> window{ 2, b, b + 1, b + 2 };
	pull(left - 1, window);
	CHECK(said(NAME_COMING) == 0 && said(0) == 0 && n.transport().up.queued().size() == window.size() && sent().empty());
	for (int i = 0; i < 4 && !n.transport().up.queued().empty(); i++)
		n.woken(io.wakes.back());
	CHECK(sent() == window && n.transport().up.queued().empty());
	// its bytes go ask_after_ms after it has left: pulled then, it is not here
	const uint64_t gone = n.transport().up.going_of(g)->until + ms_ns(set.ask_after_ms) + 1;
	n.tick(gone);
	io.out.clear();
	pull(gone, { 1 });
	CHECK(said(0) == 1 && !n.transport().up.bytes(1, z));
	CHECK(!io.logged("WRONG"));
}

// An all-reduce's partial sums are kept only until they are all in: then their sum is, and the sum is given to a
// node that pulls one of them. What a node made stays for steps_kept steps, what it took goes
// when it is used. Partial sums that come before their all-reduce are kept only while there is room.
void test_sum_kept()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	set.steps_kept = 2;
	set.early_partials_kb = 1;
	set.slices_save_ms = 1e9;	// partial sums whole, whatever their size: no saving reaches it (test_slices: in slices)
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// shard 0: stage 0, with shard 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;		// a prompt of one token (step 0); the client has the tokens of steps 0 .. 4
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	q.tokens = { 70, 71, 72, 73, 74 };
	start_request(n, 2 * S, q);
	const NodeRequest &c = n.requests().at(1);
	CHECK(c.computing.on() && c.computing.step() == 0);
	uint64_t t = 2 * S;
	auto value = [&](ValueName nm, std::vector<char> d, int32_t top = -1) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, nm.step, 1);
		set_name(m.h, nm);
		m.h.aux2 = (uint32_t)(top + 1);	// how far the sender knows the last stage to be
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	auto pull = [&](std::vector<ValueName> names) {
		Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.data = pack_names(names);
		io.out.clear();
		n.message(++t, std::move(m));
	};
	auto partial = [&](uint8_t allreduce, int shard, int32_t step = 0) { return ValueName{ V_PARTIAL, allreduce, shard, step }; };
	auto sum = [&](uint8_t allreduce, int32_t step = 0) { return ValueName{ V_SUM, allreduce, 0, step }; };
	auto hidden = [&](int32_t step) { return ValueName{ V_HIDDEN, 0, 0, step }; };
	// its own partial sum: kept and given while the other shard's is not in
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3 });
	CHECK(c.computing.allreduce() == 0 && c.kept.has(partial(0, 0)) && io.sums.empty());
	CHECK(n.counts().pushed == 1 && n.counts().pushed_bytes == 1 && n.counts().pushed_late == 0);	// a multicast: once
	pull({ partial(0, 0) });	// its multicast is still on its way: not sent again, said to be coming
	CHECK(io.out.size() == 1 && why_of(io.out[0].second) == REC_NO);
	CHECK(n.counts().answered == 0 && n.counts().said_no == 1);
	t += 1000000000ULL;
	pull({ partial(0, 0) });
	CHECK(io.out.size() == 1 && io.out[0].first == 5 && value_name(io.out[0].second.h) == partial(0, 0));
	CHECK(n.counts().answered == 1 && n.counts().answered_bytes == 1);	// pulled late, but it pushes by its
	CHECK(n.counts().shown_late == 0);					// records anyway: not counted
	pull({ partial(0, 0) });	// ... and that answer too
	CHECK(io.out.size() == 1 && why_of(io.out[0].second) == REC_NO);
	// the other shard's partial sum comes: the partial sums are given to the compute side to add (its own kept
	// meanwhile, nothing pulled, the others' not given again); the sum it gives back is kept, the others' partial
	// sums go, its own stays until it has the sum of its next all-reduce
	value(partial(0, 1), { 4 });
	CHECK(io.adds.size() == 1 && io.adds[0].partials == (std::vector<std::vector<char>>{ { 3 }, { 4 } }) && io.sums[0][0] == 7);
	CHECK(c.computing.allreduce() == 0 && c.computing.adding() == 0 && c.computing.allreduces_done() == 0);
	CHECK(c.kept.has(partial(0, 0)) && !c.kept.has(partial(0, 1)) && !c.kept.has(sum(0)));
	n.tick(t += 100 * MS);
	CHECK(c.wait.values().empty() && io.adds.size() == 1);
	value(partial(0, 1), { 4 });
	CHECK(io.adds.size() == 1);
	pull({ partial(0, 0) });
	CHECK(io.out.size() == 1 && value_name(io.out[0].second.h) == partial(0, 0) && io.out[0].second.data[0] == 3);
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 1 && io.sums[0][0] == 7 && c.computing.allreduce() == -1 && c.computing.adding() == -1 && c.computing.allreduces_done() == 1);
	CHECK(c.kept.has(sum(0)) && c.kept.has(partial(0, 0)) && !c.kept.has(partial(0, 1)) && c.kept.size() == 2);
	// pulled both partial sums: the sum, once
	pull({ partial(0, 0), partial(0, 1) });
	CHECK(io.out.size() == 1 && value_name(io.out[0].second.h) == sum(0) && io.out[0].second.data[0] == 7);
	CHECK(n.counts().answered == 3 && n.counts().shown_late == 0);
	// a partial sum of an all-reduce that has its sum is not taken again
	value(partial(0, 1), { 4 });
	CHECK(c.kept.size() == 2);
	// before their all-reduce: the next all-reduce's partial sum is taken whatever its size, the ones beyond while
	// there is room (1 KB here)
	value(partial(1, 1), std::vector<char>(4000, 1));
	CHECK(c.kept.has(partial(1, 1)));
	value(partial(2, 1), std::vector<char>(2000, 1));
	CHECK(!c.kept.has(partial(2, 1)));
	value(partial(2, 1), std::vector<char>(500, 1));
	CHECK(c.kept.has(partial(2, 1)));
	value(partial(3, 1), std::vector<char>(600, 1));
	CHECK(!c.kept.has(partial(3, 1)));
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 1, std::vector<char>(4000, 1));
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 2 && io.sums[1][0] == 2 && c.computing.allreduces_done() == 2);
	CHECK(!c.kept.has(partial(0, 0)) && c.kept.has(partial(1, 0)));	// its own of all-reduce 0 gone
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 2, std::vector<char>(500, 2));
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 3 && io.sums[2][0] == 3 && c.computing.allreduces_done() == 3);
	// waiting at an all-reduce, given the sum by a node that has it: the compute side goes on
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 3, { 9 });
	CHECK(c.computing.allreduce() == 3 && io.sums.size() == 3);
	value(sum(3), { 42, 0, 0, 0, 0, 0, 0, 0 });
	CHECK(io.sums.size() == 4 && io.sums[3][0] == 42 && c.computing.allreduce() == -1);
	CHECK(c.kept.size() == 5 && c.kept.has(sum(3)) && c.kept.at(sum(3)).mine && c.kept.has(partial(3, 0)));
	// the step's end: what the stage hands on is kept with the sums
	auto done = [&](int32_t step) {
		StepResult d;
		d.hidden = { 1, 2, 3 };
		n.done(++t, n.membership().load_epoch(), 1, c.state.version(), step, std::move(d));
	};
	done(0);
	CHECK(c.state.done() == 0 && c.kept.size() == 6 && c.kept.has(hidden(0)) && c.computing.on() && c.computing.step() == 1);
	// What it made stays while a node at the front of a shard can need it: until the last stage is
	// steps_kept steps beyond it (2 here; the prompt's chunk: chunks_kept, 1), the other shard of its stage past it
	// too. How far the last stage is comes with every value. Its own progress drops nothing.
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 1, 0, { 1 });
	value(partial(0, 1, 1), { 1 });
	io.give_sums(n, ++t);
	done(1);
	done(2);
	done(3);
	CHECK(c.kept.size() == 10 && c.computing.on() && c.computing.step() == 4 && n.top(c) == -1);
	{	// node 5, of shard 1, at step 3 too (its record): the other shard of its stage needs none of it
		NodeRecord r;
		r.shard = 1;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = 1;
		r.requests = { RequestStatus{ 1, 3 } };
		n.message(++t, record_msg(r, 5));
	}
	value(partial(0, 1, 4), { 1 }, 1);		// the last stage has done step 1: the chunk (step 0) goes
	n.tick(++t);
	CHECK(n.top(c) == 1 && c.kept.size() == 6 && !c.kept.has(hidden(0)) && c.kept.has(sum(0, 1)) && c.kept.has(hidden(1)));
	value(partial(1, 1, 4), { 1 }, 3);		// step 3: what was made at step 1 goes
	n.tick(++t);
	CHECK(c.kept.size() == 4 && !c.kept.has(sum(0, 1)) && !c.kept.has(hidden(1)) && c.kept.has(hidden(2)) && c.kept.has(hidden(3)));
	// pulled a partial sum of a step whose values are gone: its record, with the name
	pull({ partial(0, 0, 1) });
	CHECK(io.out.size() == 1 && io.out[0].second.h.type == K_RECORD && why_of(io.out[0].second) == REC_NO);
	CHECK(n.counts().said_no == 3 && n.counts().answered == 3);
	// a partial sum of a step done is not taken
	value(partial(0, 1, 3), { 1 });
	CHECK(c.kept.size() == 4);
	// Node 0, of the same shard, says it can go on: it pushes the partial sums, not this node. What it made
	// pulled late by node 5 (of shard 1: it takes them), this node pushes to node 5 too for two poll periods
	// (Pushing to the late): counted apart.
	t += 3000000000ULL;
	for (const int x : { 0, 5 }) {
		NodeRecord r;
		r.shard = x % 4;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = x == 5 ? 2 : 1;
		r.requests = { RequestStatus{ 1, 3 } };
		n.message(++t, record_msg(r, x));
	}
	const NodeCounts was = n.counts();
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 4, 0, { 5 });
	CHECK(n.counts().pushed == was.pushed);
	t += 1000000000ULL;
	pull({ hidden(3) });
	CHECK(io.out.size() == 1 && n.counts().answered == was.answered + 1 && n.counts().shown_late == was.shown_late + 1);
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 4, 1, { 6 });
	CHECK(n.counts().pushed == was.pushed + 1 && n.counts().pushed_late == was.pushed_late + 1 &&
	      n.counts().pushed_late_bytes == was.pushed_late_bytes + 1);
	CHECK(!io.logged("WRONG"));
}

// What a node holds of a request's values, kept as they come and go (KeptValues::bytes and first_step, which every event
// asks: Node::measure): after each of KeptValues' transitions, what a walk over the values finds
void test_kept_counts()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	const ValueRoles r(lay, 0);	// on shard 0, of stage 0 (not the last), with shard 1
	KeptValues k;
	auto walked = [&] {	// and each value found by its name, the names in order within a step
		uint64_t bytes = 0;
		int32_t first = INT32_MAX;
		size_t n_ = 0;
		bool found = true, ordered = true;
		ValueName before;
		bool any = false;
		k.each([&](const ValueName &n, const Value &v) {
			bytes += v.data.size();
			first = std::min(first, n.step);
			n_++;
			found = found && k.of(n) == &v;
			ordered = ordered && (!any || before.step != n.step || before < n);
			before = n;
			any = true;
		});
		return k.bytes() == bytes && k.first_step() == first && k.size() == n_ && found && ordered;
	};
	auto of = [](size_t bytes) {
		Value v;
		v.data.assign(bytes, 1);
		return v;
	};
	auto partial = [](uint8_t allreduce, int shard, int32_t step) { return ValueName{ V_PARTIAL, allreduce, shard, step }; };
	auto sum = [](uint8_t allreduce, int32_t step) { return ValueName{ V_SUM, allreduce, 0, step }; };
	auto hidden = [](int g, int32_t step) { return ValueName{ V_HIDDEN, 0, g, step }; };
	CHECK(walked() && k.bytes() == 0 && k.first_step() == INT32_MAX);
	for (int32_t s = 0; s < 4; s++) {
		k.keep(partial(0, 0, s), of(10 + s));
		k.keep(partial(0, 1, s), of(20 + s));
		k.keep(partial(1, 1, s), of(30));
		k.keep(hidden(0, s), of(40));
		k.keep(hidden(1, s), of(50));	// the last stage's input to the head
	}
	k.keep(partial(HEAD_ALLREDUCE, 0, 1), of(60));	// this node's partial sum of the head
	CHECK(walked() && k.size() == 21 && k.first_step() == 0);
	k.keep(hidden(0, 0), of(7));	// in place of the one it had
	CHECK(walked() && k.at(hidden(0, 0)).data.size() == 7);
	CHECK(!k.try_keep(hidden(0, 0), of(9)).second && walked() && k.at(hidden(0, 0)).data.size() == 7);
	CHECK(k.try_keep(sum(1, 0), of(70)).second && walked());
	CHECK(k.take(hidden(1, 0)).data.size() == 50 && walked());
	k.drop(hidden(1, 0));	// none: nothing goes
	k.drop(partial(1, 1, 0));
	CHECK(walked() && k.size() == 20);
	// a sum that came takes the place of the other shard's partial sum
	Msg m = make_msg((uint16_t)K_VALUE, 1, 0, 1, 1);
	m.data.assign(80, 2);
	const std::vector<ValueName> stood = k.came(sum(0, 1), std::move(m), 5, r, 0);
	CHECK(walked() && stood.size() == 1 && !k.has(partial(0, 1, 1)) && k.has(partial(0, 0, 1)) && k.has(sum(0, 1)));
	// a whole state's giver's values up to step 5: one it has stays, one past the step is not given
	std::vector<SnapshotValue> given;
	given.push_back(SnapshotValue{ hidden(0, 5), 0, 1, false, false, std::vector<char>(90, 3) });
	given.push_back(SnapshotValue{ hidden(0, 1), 0, 1, false, false, std::vector<char>(91, 3) });
	given.push_back(SnapshotValue{ hidden(0, 6), 0, 1, false, false, std::vector<char>(92, 3) });
	k.values_given(5, std::move(given), 6);
	CHECK(walked() && k.has(hidden(0, 5)) && !k.has(hidden(0, 6)) && k.at(hidden(0, 1)).data.size() == 40);
	// all-reduce 0 of step 2 has its sum: the other shard's partial sum of it goes, and this shard's own of the others;
	// the head's stays
	k.allreduce_done(2, 0, 0, false);
	CHECK(walked() && !k.has(partial(0, 1, 2)) && k.has(partial(0, 0, 2)) && !k.has(partial(0, 0, 1)) &&
	      !k.has(partial(0, 0, 3)) && k.has(partial(1, 1, 3)) && k.has(partial(HEAD_ALLREDUCE, 0, 1)));
	// what the drop rule lets go (Node::settle): what this node made and took up to step 1, the head's values not
	auto head = [](const ValueName &n) { return (n.kind == V_HIDDEN && n.at == 1) || n.allreduce == HEAD_ALLREDUCE; };
	k.drop_matching([&](const ValueName &n, const Value &) { return !head(n); }, 1);
	CHECK(walked() && !k.has(hidden(0, 1)) && !k.has(sum(1, 0)) && !k.has(partial(1, 1, 1)) && k.has(hidden(1, 1)) &&
	      k.first_step() == 1);
	// the head's input up to step 2; this node's partial sum of it stays
	k.drop_matching([&](const ValueName &n, const Value &) { return n.kind == V_HIDDEN && n.at == 1; }, 2);
	CHECK(walked() && !k.has(hidden(1, 2)) && k.has(partial(HEAD_ALLREDUCE, 0, 1)) && k.first_step() == 1);
	k.drop_matching([&](const ValueName &n, const Value &) { return head(n); }, 3);
	CHECK(walked() && !k.has(partial(HEAD_ALLREDUCE, 0, 1)) && k.first_step() == 2);
	k.keep(hidden(1, 7), of(5));
	k.state_dropped(false, r);	// the head's input is of no state: it stays
	CHECK(walked() && k.size() == 1 && k.bytes() == 5 && k.first_step() == 7);
	k.state_dropped(true, r);
	CHECK(walked() && k.bytes() == 0 && k.first_step() == INT32_MAX);
}

// While the compute side adds an all-reduce's partial sums whole, it goes on with the sum it makes: a sum that comes
// from a node meanwhile (the same bits) is kept, not given to it, and the all-reduce ends once the compute side gives
// its sum back
void test_sum_while_adding()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	set.slices_save_ms = 1e9;	// partial sums whole
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// shard 0: stage 0, with shard 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	q.tokens = { 70, 71, 72, 73, 74 };
	start_request(n, 2 * S, q);
	const NodeRequest &c = n.requests().at(1);
	CHECK(c.computing.on() && c.computing.step() == 0);
	uint64_t t = 2 * S;
	auto value = [&](ValueName nm, std::vector<char> d) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, nm.step, 1);
		set_name(m.h, nm);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	const ValueName other{ V_PARTIAL, 0, 1, 0 }, sum{ V_SUM, 0, 0, 0 };
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3 });
	value(other, { 4 });
	CHECK(io.adds.size() == 1 && io.sums.size() == 1 && c.computing.adding() == 0);
	value(sum, { 7 });
	CHECK(io.sums.size() == 1 && c.computing.allreduce() == 0 && c.computing.adding() == 0 && c.kept.has(sum));
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 1 && c.computing.allreduce() == -1 && c.computing.allreduces_done() == 1 && c.kept.at(sum).mine);
	CHECK(!io.logged("WRONG"));
}

// A value made long ago is pulled as soon as it is waited for; one at the front after the
// wait, and again at once (once) when a node of the stage tells of the next step, having had it. Node 8 on
// shard 2 (stage 1 of three, with shard 3); node 0 on shard 0 makes its input, node 3 on shard 3 the other
// partial sum of each all-reduce.
void test_made_pulled_at_once()
{
	Layout lay = ring_layout(3, 2, 12, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 8, io, io);
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	uint64_t t = 2 * S;
	uint32_t counter = 0;
	auto told = [&](int x, int shard, int32_t done) {
		NodeRecord r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, done } };
		Msg m = record_msg(r, x);
		n.message(++t, std::move(m));
	};
	auto value = [&](int from, ValueName nm, std::vector<char> d, int32_t pos) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, nm.step, 1);
		set_name(m.h, nm);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = from;
		m.h.pos = pos;
		m.h.T = 1;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	auto hidden_in = [&](int32_t step) {	// stage 0's output of a step: M, last, the token, the bytes
		WireWriter w;
		w.put<int32_t>(1);
		w.put<int32_t>(7);
		w.put<int32_t>(5);
		w.put<int32_t>(0);
		value(0, ValueName{ V_HIDDEN, 0, 0, step }, w.d, step);
	};
	// pulled that name now, and from whom
	auto pulled = [&](ValueName nm) {
		std::set<int> to;
		for (const auto &[x, m] : io.out) {
			std::vector<ValueName> names;
			if (m.h.type == K_PULL && unpack_names(m.data, names) && std::count(names.begin(), names.end(), nm))
				to.insert(x);
		}
		return to;
	};
	auto done = [&](int32_t step) {
		StepResult d;
		d.hidden = { 1 };
		n.done(++t, n.membership().load_epoch(), 1, n.requests().at(1).state.version(), step, std::move(d));
	};
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	start_request(n, t, q);
	told(0, 0, -1);
	told(3, 3, -1);
	hidden_in(0);
	const NodeRequest &c = n.requests().at(1);
	CHECK(c.computing.on() && c.computing.step() == 0);
	// at the front: the other shard's partial sum is on its way; not pulled before the wait
	io.out.clear();
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3 });
	n.tick(t += 10 * MS);
	CHECK(pulled(ValueName{ V_PARTIAL, 0, 3, 0 }).empty());
	// node 3 says it has done step 2: the partial sum was made; pulled at the next tick, not after the wait
	CHECK(n.counts().pulls == 0 && n.counts().pulls_at_once == 0);
	told(3, 3, 2);
	n.tick(t += 10 * MS);
	CHECK(pulled(ValueName{ V_PARTIAL, 0, 3, 0 }) == std::set<int>{ 3 });
	CHECK(n.counts().pulls == 1 && n.counts().pulls_at_once == 1 && n.counts().pulled_partials == 1 && n.counts().pulled_inputs == 0);
	value(3, ValueName{ V_PARTIAL, 0, 3, 0 }, { 4 }, 0);
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 1 && c.computing.allreduces_done() == 1);
	// the next all-reduce: pulled at once, as the partial sum goes out
	io.out.clear();
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 1, { 3 });
	CHECK(pulled(ValueName{ V_PARTIAL, 1, 3, 0 }) == std::set<int>{ 3 });
	CHECK(n.counts().pulls_at_once == 2 && n.counts().pulled_partials == 2);
	value(3, ValueName{ V_PARTIAL, 1, 3, 0 }, { 4 }, 0);
	// the step done: the next one's input, made long ago, pulled at once from the node that makes it
	io.out.clear();
	done(0);
	CHECK(!c.computing.on() && pulled(ValueName{ V_HIDDEN, 0, 0, 1 }) == std::set<int>{ 0 });
	CHECK(n.counts().pulls_at_once == 3 && n.counts().pulled_inputs == 1 && n.counts().pulled_partials == 2);
	hidden_in(1);
	done(1);
	hidden_in(2);
	io.out.clear();
	done(2);
	// step 3 is beyond what anyone said: its input is waited for
	CHECK(c.state.done() == 2 && pulled(ValueName{ V_HIDDEN, 0, 0, 3 }).empty());
	n.tick(t += 10 * MS);
	CHECK(pulled(ValueName{ V_HIDDEN, 0, 0, 3 }).empty());
	const NodeCounts was = n.counts();
	n.tick(t += ms_ns(set.ask_after_ms) + 30 * MS);
	CHECK(pulled(ValueName{ V_HIDDEN, 0, 0, 3 }) == std::set<int>{ 0 });
	CHECK(n.counts().pulls == was.pulls + 1 && n.counts().pulled_inputs == was.pulled_inputs + 1 &&
	      n.counts().pulls_at_once == was.pulls_at_once);	// after the wait, not at once
	CHECK(!io.logged("WRONG"));

	// A token too: node 4 on shard 0 (stage 0 of two), node 2 on shard 2 makes the tokens.
	Layout lay2 = ring_layout(2, 2, 8, 2, 0);
	Settings set2 = settings_for_tests();
	set2.assign_guard = false;
	FakeIo io2;
	Node n2(lay2, default_link, set2, 4, io2, io2);
	n2.start(1 * S, 1, lay2.stores[4]);
	n2.loaded(1 * S + 1, n2.membership().load_epoch(), true);
	t = 2 * S;
	auto told2 = [&](int x, int shard, int32_t done_) {
		NodeRecord r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, done_ } };
		Msg m = record_msg(r, x);
		n2.message(++t, std::move(m));
	};
	auto pulled2 = [&](ValueName nm) {
		std::set<int> to;
		for (const auto &[x, m] : io2.out) {
			std::vector<ValueName> names;
			if (m.h.type == K_PULL && unpack_names(m.data, names) && std::count(names.begin(), names.end(), nm))
				to.insert(x);
		}
		return to;
	};
	auto done2 = [&](int32_t step) {
		StepResult d;
		d.hidden = { 1 };
		n2.done(++t, n2.membership().load_epoch(), 1, n2.requests().at(1).state.version(), step, std::move(d));
	};
	told2(2, 2, -1);
	start_request(n2, ++t, q);	// a prompt of one token (step 0), then a token a step
	const NodeRequest &c2 = n2.requests().at(1);
	CHECK(c2.computing.on() && c2.computing.step() == 0);
	io2.out.clear();
	done2(0);
	n2.tick(t += 10 * MS);
	CHECK(!c2.computing.on() && pulled2(ValueName{ V_TOKEN, 0, 0, 0 }).empty());
	told2(2, 2, 2);		// the last stage has done step 2: token 0 was made
	n2.tick(t += 10 * MS);
	CHECK(pulled2(ValueName{ V_TOKEN, 0, 0, 0 }) == (std::set<int>{ 2, 8 }));	// a token's clients have it too
	Msg tk = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
	set_name(tk.h, ValueName{ V_TOKEN, 0, 0, 0 });
	tk.h.attempt = make_attempt(1, -1);
	tk.h.aux2 = 1;
	tk.h.src = 2;
	tk.data.resize(4);
	const int32_t tok0 = 9;
	memcpy(tk.data.data(), &tok0, 4);
	n2.message(++t, std::move(tk));
	CHECK(c2.computing.on() && c2.computing.step() == 1);
	io2.out.clear();
	done2(1);		// token 1 was made too: pulled at once
	CHECK(pulled2(ValueName{ V_TOKEN, 0, 0, 1 }) == (std::set<int>{ 2, 8 }));
	auto token = [&](int32_t step) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, step, 1);
		set_name(m.h, ValueName{ V_TOKEN, 0, 0, step });
		m.h.attempt = make_attempt(1, -1);
		m.h.aux2 = 1;
		m.h.src = 2;
		m.data.resize(4);
		memcpy(m.data.data(), &tok0, 4);
		n2.message(++t, std::move(m));
	};
	auto partial = [&](int32_t step) {	// shard 1's of step's first all-reduce, its sender at its first
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, step, 1);
		set_name(m.h, ValueName{ V_PARTIAL, 0, 1, step });
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.h.aux = 1;
		m.h.T = 1;
		m.data = { 1 };
		n2.message(++t, std::move(m));
	};
	token(1);
	done2(2);
	token(2);
	io2.out.clear();
	done2(3);		// token 3: nobody said it was made
	partial(3);		// a node of this stage at step 3: it had token 2, not 3
	n2.tick(t += 10 * MS);
	CHECK(c2.state.done() == 3 && pulled2(ValueName{ V_TOKEN, 0, 0, 3 }).empty());
	n2.tick(t += ms_ns(set2.ask_after_ms));
	CHECK(pulled2(ValueName{ V_TOKEN, 0, 0, 3 }) == (std::set<int>{ 2, 8 }));	// after the wait
	io2.out.clear();
	const uint64_t at_once = n2.counts().pulls_at_once;
	// a node of this stage at step 4: it had token 3, made. The nodes asked, before that was known, have not
	// answered yet: each is asked again once it has answered, or once its answer is overdue (quiet_ms: none came
	// from it before)
	partial(4);
	CHECK(pulled2(ValueName{ V_TOKEN, 0, 0, 3 }).empty() && n2.counts().pulls_at_once == at_once + 1);
	auto no2 = [&](int x, int shard, int32_t done_, ValueName nm) {
		NodeRecord r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, done_ } };
		Msg m = record_msg(r, x, REC_NO);
		m.h.req_id = 1;
		m.data = pack_record(r, { nm });
		n2.message(++t, std::move(m));
	};
	no2(2, 2, 2, ValueName{ V_TOKEN, 0, 0, 3 });
	n2.tick(t += 10 * MS);
	CHECK(pulled2(ValueName{ V_TOKEN, 0, 0, 3 }) == (std::set<int>{ 2 }));
	io2.out.clear();
	n2.tick(t += 11 * MS);
	CHECK(pulled2(ValueName{ V_TOKEN, 0, 0, 3 }) == (std::set<int>{ 8 }));
	io2.out.clear();
	no2(2, 2, 2, ValueName{ V_TOKEN, 0, 0, 3 });	// it has not, asked since: a poll period before the next question
	partial(4);
	n2.tick(t += 10 * MS);
	CHECK(pulled2(ValueName{ V_TOKEN, 0, 0, 3 }).empty());
	CHECK(!io2.logged("WRONG"));
}

// In several domains a value that goes by multicast is known made by what shows that a node pushing it here made it,
// and only so: another domain's copy of its shard, or a node of a later stage, having done the step is no evidence
// (they push it to their own domains), and it is not pulled at once; its pusher here having done it is. Node 8 on
// shard 2 (stage 1 of three, with shard 3), one replica a domain: nodes 0-5 in domain 0, 6-11 in domain 1; shard
// 3's partial sum is made by node 3 (domain 0) and node 9 (domain 1, its pusher here).
void test_made_by_own_pushers()
{
	Layout lay = ring_layout(3, 2, 12, 2, 0);
	lay.set_domains({ 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1 });
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 8, io, io);
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	uint64_t t = 2 * S;
	uint32_t counter = 0;
	auto told = [&](int x, int shard, int32_t done) {
		NodeRecord r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, done } };
		n.message(++t, record_msg(r, x));
	};
	auto pulled = [&](ValueName nm) {
		std::set<int> to;
		for (const auto &[x, m] : io.out) {
			std::vector<ValueName> names;
			if (m.h.type == K_PULL && unpack_names(m.data, names) && std::count(names.begin(), names.end(), nm))
				to.insert(x);
		}
		return to;
	};
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	start_request(n, t, q);
	for (int x : { 0, 3, 9, 4, 10 })
		told(x, x % lay.S, -1);
	WireWriter w;	// stage 0's output of step 0: M, last, the token, the bytes
	w.put<int32_t>(1);
	w.put<int32_t>(7);
	w.put<int32_t>(5);
	w.put<int32_t>(0);
	Msg h = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
	set_name(h.h, ValueName{ V_HIDDEN, 0, 0, 0 });
	h.h.attempt = make_attempt(1, -1);
	h.h.src = 0;
	h.h.T = 1;
	h.data = w.d;
	n.message(++t, std::move(h));
	const NodeRequest &c = n.requests().at(1);
	CHECK(c.computing.on() && c.computing.step() == 0);
	const ValueName other{ V_PARTIAL, 0, 3, 0 };
	CHECK(lay.several_domains() && n.membership().roles().multicast(other));
	io.out.clear();
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3 });
	told(3, 3, 2);	// the other domain's copy
	told(4, 4, 2);	// a later stage, either domain
	told(10, 4, 2);
	n.tick(t += 5 * MS);
	CHECK(pulled(other).empty() && n.counts().pulls == 0 && n.counts().pulls_at_once == 0);
	told(9, 3, 2);	// its pusher here
	n.tick(t += 5 * MS);
	CHECK(pulled(other).count(9) && n.counts().pulls_at_once == 1);
	CHECK(!io.logged("WRONG"));
}

// POLL_DONE: a client's poll that says it has every token: the node lets the request go (its state, values and
// checkpoints), says nothing more of it in its record, keeps its tokens and answers a pull of one, and does
// nothing more for it (the request again, its ticks)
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
	start_request(n, 2 * S, q);
	const NodeRequest &c = n.requests().at(1);
	CHECK(c.state.held() && c.computing.on() && c.kept.tokens().size() == 2 && io.jobs.size() == 1);
	Snapshot sv;
	sv.M = 1;
	sv.last = 7;
	sv.n_past = 22;
	sv.tokens = { { 0, 70 }, { 1, 71 }, { 2, 72 } };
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
	CHECK(!c.over && io.out.size() == 1 && unpack_record(io.out[0].second.data, rec, names) && rec.requests.size() == 1);
	poll(4 * S, POLL_DONE);
	CHECK(c.over && !c.state.held() && !c.computing.on() && (c.kept.size() == 0) && c.kept.tokens().size() == 2);
	CHECK(!n.checkpoints().of(1) && io.drops == 1 && io.logged("request 1 is over"));
	// its record says it is over, nothing else of it (told on: Drop)
	CHECK(io.out.size() == 1 && unpack_record(io.out[0].second.data, rec, names) && rec.requests.size() == 1 && rec.requests[0].over &&
	      rec.checkpoints.empty());
	// nothing more is done for it: the request again, a checkpoint, a value, a state given are not taken; its ticks
	// ask nobody for anything (a node without its state asks for one: state transfer)
	const size_t jobs = io.jobs.size();
	io.out.clear();
	n.message(5 * S, request_msg(q, r1, 2 * lay.N));
	CHECK(!c.state.held() && io.jobs.size() == jobs);
	Msg cp2 = make_msg((uint16_t)K_CHECKPOINT, 1, 0, 0, 0);
	cp2.h.attempt = r1;
	cp2.h.src = 0;
	cp2.h.to = 0;
	cp2.h.step = 2;
	cp2.data = pack_snapshot(sv);
	n.message(5 * S + 1, std::move(cp2));
	CHECK(!n.checkpoints().of(1) && io.flash.empty());
	Msg v = make_msg((uint16_t)K_VALUE, 1, 0, 3, 1);
	set_name(v.h, ValueName{ V_PARTIAL, 0, 1, 3 });
	v.h.attempt = r1;
	v.h.src = 5;
	v.data = std::vector<char>(8, 1);
	n.message(5 * S + 2, std::move(v));
	CHECK((c.kept.size() == 0));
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
	const int32_t first = c.kept.tokens().begin()->first;
	pm.data = pack_names({ ValueName{ V_TOKEN, 0, 0, first } });
	io.out.clear();
	n.message(10 * S, std::move(pm));
	CHECK(io.out.size() == 1 && io.out[0].first == 8 && value_name(io.out[0].second.h) == (ValueName{ V_TOKEN, 0, 0, first }));
	CHECK(!io.logged("WRONG"));
}

// prompts_at_once: a node of stage 0 has at most prompts_at_once requests in their prompt at once; in the order of the
// requests' keys; it gives one back to an earlier one, unless that one is through step 0 somewhere;
// one heard to be through step 0 is taken up again whatever the limit.
void test_admit()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.prompts_at_once = 1;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// home shard 0, stage 0
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	CHECK(n.membership().ready() && n.membership().shard() == 0 && lay.stage(0) == 0 && lay.last_stage(2));
	auto request = [&](uint64_t t, uint32_t req_id, uint64_t key) {
		Request q;
		q.key = key;
		q.n_gen = 8;
		q.prompt.assign(20, 5);
		start_request(n, t, q, req_id);
	};
	std::map<int, uint32_t> counter;
	auto record = [&](uint64_t t, int from, int32_t shard, uint32_t req_id, int32_t done) {
		NodeRecord r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter[from];
		r.requests = { RequestStatus{ req_id, done } };
		Msg m = record_msg(r, from);
		n.message(t, std::move(m));
	};
	auto ticks = [&](uint64_t from, uint64_t to) {
		for (uint64_t t = from; t < to; t += n.tick_ns())
			n.tick(t);
	};
	auto started = [&](uint32_t req_id) {
		int k = 0;
		for (const auto &[c, i] : io.jobs)
			k += c == req_id && i == 0;
		return k;
	};
	request(2 * S, 2, 200);
	CHECK(started(2) == 1 && n.admission().holds(n.requests().at(2)));
	request(2 * S + 1, 3, 300);		// full
	ticks(2 * S + 2, 3 * S);
	CHECK(started(3) == 0 && n.admission().waits(n.requests().at(3)));
	// an earlier one: request 2 is given back (its step 0 is not done, and not heard done)
	request(3 * S, 1, 100);
	ticks(3 * S + 1, 4 * S);
	const NodeRequest &c1 = n.requests().at(1), &c2 = n.requests().at(2);
	CHECK(started(1) == 1 && io.logged("gives back request 2 for 1"));
	CHECK(!c2.computing.on() && c2.state.held() && c2.state.done() == -1 && n.admission().waits(c2) && started(3) == 0);
	// node 5, of shard 1, has done step 0 of request 2 with this shard's partial sum: it is taken up again
	record(4 * S, 5, 1, 2, 0);
	ticks(4 * S + 1, 5 * S);
	CHECK(n.admission().passed(c2) && started(2) == 2 && n.admission().holds(c1) && n.admission().holds(c2) && started(3) == 0);
	// an earlier one again: it holds two, so giving one back makes no room; it waits
	request(5 * S, 0, 50);
	ticks(5 * S + 1, 6 * S);
	CHECK(started(0) == 0 && n.admission().holds(c1) && n.admission().holds(c2) && n.admission().waits(n.requests().at(0)));
	// node 6, of the last stage, has done the prompt's last step (step 0) of 2: not through its prompt
	// yet, the values of that step are still kept
	record(6 * S - S / 2, 6, 2, 2, 0);
	ticks(6 * S - S / 2 + 1, 6 * S);
	CHECK(!n.admission().finished(c2) && started(0) == 0);
	// it has done step 1: through; now this node holds one, and gives back 1 (not through step 0), not 2
	record(6 * S, 6, 2, 2, 1);
	ticks(6 * S + 1, 7 * S);
	CHECK(n.admission().finished(c2) && io.logged("gives back request 1 for 0") && started(0) == 1 && started(3) == 0);
	record(7 * S, 6, 2, 0, 1);	// 0 through its prompt: 1 again, 3 after it
	ticks(7 * S + 1, 8 * S);
	CHECK(started(1) == 2 && started(3) == 0);
	record(8 * S, 6, 2, 1, 1);
	ticks(8 * S + 1, 9 * S);
	CHECK(started(3) == 1);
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
	set.transfer_values = true;	// the whole state given carries its values (turned off below to compare)
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// shard 0: stage 0, with shard 1; node 0 is on shard 0 too
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	uint64_t t = 2 * S;
	auto request = [&](int m, int n_gen) {
		Request q;
		q.n_gen = n_gen;
		q.prompt.assign(m, 5);
		start_request(n, ++t, q);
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
		set_name(m.h, nm);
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
	CHECK(io.logged("do not add up") && io.adds.empty() && c.computing.allreduce() == 0 && c.kept.has(mine) && !c.kept.has(other));
	CHECK(c.kept.at(mine).data == std::vector<char>{ 3 });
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
	CHECK(c.computing.allreduces_done() == 1 && c.kept.size() == 2 && c.kept.has(s0) && c.kept.at(s0).data[0] == 7 && c.kept.has(mine));
	// late answers: of the state before (state version), of the shard before (load epoch)
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version() - 1, 0, 1, { 1 });
	n.partial_out(++t, n.membership().load_epoch() - 1, 1, c.state.version(), 0, 1, { 1 });
	CHECK(c.computing.allreduce() == -1 && c.kept.size() == 2);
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
	      value_name(io.out[0].second.h) == (ValueName{ V_STATE, 0, 0, 0, 0, 1 }) && n.transport().up.queued().size() == 1);
	for (int i = 0; i < 4 && !n.transport().up.queued().empty(); i++)
		n.woken(io.wakes.back());
	CHECK(io.out.size() == 2 && io.out[1].first == 0 && n.transport().up.queued().empty());
	const Msg &sn = io.out[1].second;
	Snapshot got;
	CHECK(sn.h.type == K_STATE && value_name(sn.h) == (ValueName{ V_STATE, 0, 0, 0, 0, 1 }) && unpack_snapshot(sn.data, got));
	CHECK(got.M == c.shape.M() && got.last == c.shape.last() && got.n_past == c.state.n_past() && got.blob == (std::vector<char>{ 9, 8 }));
	// its values: what it made of step 0 and keeps (its partial sum and the sum among them), as it keeps them
	{
		size_t made = 0;
		c.kept.each([&](const ValueName &nm, const Value &v) { made += v.mine && nm.step <= c.state.done(); });
		bool all_in = got.vals.size() == made, partial = false, sum = false;
		for (const SnapshotValue &x : got.vals) {
			all_in = all_in && c.kept.has(x.n) && c.kept.at(x.n).mine && c.kept.at(x.n).data == x.data;
			partial = partial || x.n == mine;
			sum = sum || x.n == s0;
		}
		CHECK(all_in && partial && sum);
	}
	// On its way: asked again while it is on its way (not yet off this node's link), it is not given again but said to
	// be on its way; once it has left, it is given again
	const BulkId g0{ 1, ValueName{ V_STATE, 0, 0, 0, 0, 1 }, 0 };
	CHECK(c.transfer.given().at(0) == std::get<1>(g0) && n.checkpoints().given_coming(g0));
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
	// a copy of its own, the first's bytes still here (for its pieces pulled again)
	CHECK(value_name(io.out[0].second.h) == (ValueName{ V_STATE, 0, 0, 0, 0, 2 }) && value_name(io.out[1].second.h) == value_name(io.out[0].second.h) &&
	      n.transport().up.bytes(1, std::get<1>(g0)) && n.transport().up.bytes(1, value_name(io.out[0].second.h)));
	// without transfer_values, the state alone
	set.transfer_values = false;
	t = n.transport().up.going_of(BulkId{ 1, c.transfer.given().at(0), 0 })->until;	// the copy given last
	ask0(t);
	io.out.clear();
	n.snapshot_ready(++t, n.membership().load_epoch(), 1, c.state.version(), c.state.n_past(), { 9, 8 });
	for (int i = 0; i < 4 && !n.transport().up.queued().empty(); i++)
		n.woken(io.wakes.back());
	CHECK(io.out.size() == 2);	// the state (at once, the link free) and the word
	for (const auto &[x, m] : io.out)
		if (!m.data.empty())
			CHECK(unpack_snapshot(m.data, got) && got.vals.empty());
	set.transfer_values = true;
	// transfer_values: a value another node there holds by its record is carried all the same (node 5, of the stage, did step 0
	// in this attempt and keeps the sum): the node taking the state is to hold what computing the step would have
	// left on it
	PeerStatus five;
	five.done = 0;
	c.peers.record_in(5, five);
	ProtocolTest::directory(n).learn(5, lay.home(5), true, 1);
	ProtocolTest::contact(ProtocolTest::contacts(n), 5).heard_from(t, true, false);
	t = n.transport().up.going_of(BulkId{ 1, c.transfer.given().at(0), 0 })->until;	// the copy given last
	ask0(t);
	io.out.clear();
	n.snapshot_ready(++t, n.membership().load_epoch(), 1, c.state.version(), c.state.n_past(), { 9, 8 });
	for (int i = 0; i < 4 && !n.transport().up.queued().empty(); i++)
		n.woken(io.wakes.back());
	CHECK(io.out.size() == 2);
	{
		size_t made = 0;
		c.kept.each([&](const ValueName &nm, const Value &v) { made += v.mine && nm.step <= c.state.done(); });
		for (const auto &[x, m] : io.out)
			if (!m.data.empty())
				CHECK(unpack_snapshot(m.data, got) && made >= 2 && got.vals.size() == made && got.blob == (std::vector<char>{ 9, 8 }));
	}
	c.peers.forget(5);
	// the compute side lost the state: as if it had none (a late word of it, nothing). Nothing farther known of its
	// shard, it takes the empty state (Get); node 0, on shard 0 too, farther on, it asks for its state
	n.lost(++t, n.membership().load_epoch(), 1, c.state.version() - 1);
	CHECK(c.state.held());
	const uint32_t g = c.state.version();
	n.lost(++t, n.membership().load_epoch(), 1, g);
	CHECK(!c.state.held() && c.state.version() == g + 1 && io.logged("lost its state"));
	n.tick(++t);
	CHECK(c.state.held() && c.state.done() == -1 && io.logged("starts from the empty state"));
	NodeRecord r0;		// node 0 is ready on shard 0, and has done step 2
	r0.shard = 0;
	r0.ready = true;
	r0.version = r0.counter = 1;
	r0.requests = { RequestStatus{ 1, 2 } };
	Msg rm = record_msg(r0, 0, 0);
	n.message(++t, std::move(rm));
	n.lost(++t, n.membership().load_epoch(), 1, c.state.version());
	CHECK(!c.state.held() && !c.computing.on());
	io.out.clear();
	n.tick(t + 600 * MS);	// it asks node 0 for its state
	bool asked = false;
	for (const auto &[x, m] : io.out)
		asked = asked || (m.h.type == K_STATE_REQ && x == 0);
	CHECK(asked);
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

// A node that comes to a step that stopped half done (its shard was empty) waits once, at the
// first all-reduce; what it is given then says how far the stage is in the step, and the all-reduces before
// that are pulled at once. Node 8 on shard 2 (stage 1 of three, with shard 3); node 3 on shard 3.
void test_mid_step_pulled_at_once()
{
	Layout lay = ring_layout(3, 2, 12, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 8, io, io);
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	uint64_t t = 2 * S;
	uint32_t counter = 0;
	auto told = [&](int x, int shard, int32_t done) {
		NodeRecord r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, done } };
		n.message(++t, record_msg(r, x));
	};
	auto value = [&](ValueName nm, std::vector<char> d, int32_t allreduces = 0, int from = 3) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, nm.step, 1);
		set_name(m.h, nm);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = from;
		m.h.pos = nm.step;
		m.h.T = 1;
		m.h.aux = allreduces;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	auto pulled = [&](ValueName nm) {
		std::set<int> to;
		for (const auto &[x, m] : io.out) {
			std::vector<ValueName> names;
			if (m.h.type == K_PULL && unpack_names(m.data, names) && std::count(names.begin(), names.end(), nm))
				to.insert(x);
		}
		return to;
	};
	auto partial = [](uint8_t allreduce) { return ValueName{ V_PARTIAL, allreduce, 3, 0 }; };
	auto sum = [](uint8_t allreduce) { return ValueName{ V_SUM, allreduce, 1, 0 }; };
	Request r;
	r.n_gen = 8;
	r.prompt.assign(1, 5);
	start_request(n, t, r);
	told(0, 0, -1);
	told(3, 3, -1);
	WireWriter w;	// stage 0's output of step 0: M, last, the token, the bytes
	w.put<int32_t>(1);
	w.put<int32_t>(7);
	w.put<int32_t>(5);
	w.put<int32_t>(0);
	value(ValueName{ V_HIDDEN, 0, 0, 0 }, w.d, -1, 0);
	const NodeRequest &c = n.requests().at(1);
	CHECK(c.computing.on() && c.computing.step() == 0);
	// all-reduce 0: nothing says the partial sum was made; pulled after the wait. Node 3 has the sum of the
	// first three all-reduces: it gives all-reduce 0's, and says so
	io.out.clear();
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3 });
	n.tick(t += 10 * MS);
	CHECK(pulled(partial(0)).empty());
	n.tick(t += ms_ns(set.quiet_ms) + 30 * MS);
	CHECK(pulled(partial(0)) == std::set<int>{ 3 });
	value(sum(0), { 7, 0, 0, 0, 0, 0, 0, 0 }, 3);
	CHECK(io.sums.size() == 1 && c.computing.allreduces_done() == 1 && c.arrivals.told_step() == 0 && c.arrivals.told_allreduces() == 3);
	// all-reduces 1 and 2: pulled at once, as its partial sum goes out
	for (uint8_t s = 1; s <= 2; s++) {
		io.out.clear();
		n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, s, { 3 });
		CHECK(pulled(partial(s)) == std::set<int>{ 3 });
		value(sum(s), { 7, 0, 0, 0, 0, 0, 0, 0 }, 3);
		CHECK(c.computing.allreduces_done() == s + 1);
	}
	// all-reduce 3: the stage's front; waited for
	io.out.clear();
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 3, { 3 });
	n.tick(t += 10 * MS);
	CHECK(pulled(partial(3)).empty());
	// what it sends says how far it is: a partial sum of the step it computes, its all-reduces with their sum
	bool says = false;
	n.tick(t += ms_ns(set.quiet_ms) + 30 * MS);
	Msg q = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
	q.h.attempt = make_attempt(1, -1);
	q.h.src = 3;
	q.data = pack_names({ ValueName{ V_PARTIAL, 3, 2, 0 }, ValueName{ V_PARTIAL, 1, 2, 0 } });
	io.out.clear();
	n.message(++t, std::move(q));
	for (const auto &[x, m] : io.out)
		says = says || (x == 3 && m.h.type == K_VALUE && value_name(m.h) == ValueName{ V_PARTIAL, 3, 2, 0 } && m.h.aux == 3);
	CHECK(says);
	CHECK(!io.logged("WRONG"));
}

// Pull: a node that does not give a value pulled from it answers with its record and what its "no" means (it has no
// state, or is beyond it). Once no maker near by can give it, everyone is pulled from; the node waits, and concludes
// nothing of its own: the shard that makes the value is the one to make it again, as its own nodes' evidence says
// (the hold rule). Node 4 on shard 0 waits at all-reduce 0 of step 0 for shard 1's partial sum; node 0 is on shard 0
// too, nodes 1 and 5 on shard 1. A maker near by that answers no pull (silent) is not relied on: everyone is pulled
// from.
void test_dead_end()
{
	for (int mode = 0; mode < 3; mode++) {
		const bool beyond = mode == 1, silent = mode == 2;
		Layout lay = ring_layout(2, 2, 8, 2, 0);
		Settings set = settings_for_tests();
		set.assign_guard = false;
		FakeIo io;
		Node n(lay, default_link, set, 4, io, io);
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.membership().load_epoch(), true);
		uint64_t t = 2 * S;
		const ValueName want{ V_PARTIAL, 0, 1, 0 };
		std::map<int, uint32_t> counter;
		// how each node answers: 0 not yet, 1 no state, 2 beyond it
		std::map<int, int> says{ { 0, 0 }, { 1, 1 }, { 5, 0 } };
		auto told = [&](int x, bool no) {
			NodeRecord r;
			r.shard = lay.home(x);
			r.ready = true;
			r.version = 1u << 20;
			r.counter = ++counter[x];
			r.requests = { RequestStatus{ 1, says[x] == 1 ? NO_STATE : says[x] == 2 ? 2 : -1 } };
			std::vector<ValueName> names;
			if (no) {
				names.push_back(want);
				if (says[x] == 2)
					names.back().kind |= NAME_BEYOND;
			}
			Msg m = record_msg(r, x, no ? REC_NO : REC_PERIODIC);
			m.h.req_id = 1;
			m.data = pack_record(r, names);
			n.message(t, std::move(m));
		};
		for (int x : { 0, 1, 5 })
			told(x, false);
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		start_request(n, ++t, q);
		const NodeRequest &c = n.requests().at(1);
		CHECK(c.computing.on() && c.computing.step() == 0);
		n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3 });
		CHECK(c.computing.allreduce() == 0);
		// every node the partial sum (or a slice of it) is pulled from says no at once (but node 5 when silent), a pull
		// sent as it takes an answer too; every node tells its record every second
		auto run = [&](uint64_t until) {
			for (; t < until; t += n.tick_ns()) {
				io.out.clear();
				ProtocolTest::client_heard(n, 1, t);
				n.tick(t);
				for (size_t i = 0; i < io.out.size(); i++) {
					const int x = io.out[i].first;
					const Msg m = io.out[i].second;
					std::vector<ValueName> names;
					auto of_want = [&](const ValueName &w) {
						return w.kind == want.kind && w.allreduce == want.allreduce && w.at == want.at && w.step == want.step;
					};
					if (m.h.type == K_PULL && says.count(x) && !(silent && x == 5) && unpack_names(m.data, names) &&
					    std::any_of(names.begin(), names.end(), of_want))
						told(x, true);
				}
				if (t % S < n.tick_ns())
					for (int x : { 0, 1, 5 })
						told(x, false);
			}
		};
		run(6 * S);
		if (silent) {	// node 5 is there (its records come) and has said nothing of the value: no dead end
			CHECK(c.wait.reply(want, 1) == NO_HOPE && !c.wait.reply(want, 5));
			CHECK(c.wait.wide() && !c.wait.stuck() && usable(n, c) && !io.logged("a dead end"));
			continue;
		}
		CHECK(c.wait.reply(want, 1) == NO_HOPE && c.wait.reply(want, 5) == NOT_YET && c.wait.reply(want, 0) == NOT_YET);
		CHECK(!c.wait.wide() && !c.wait.stuck() && usable(n, c));	// node 5 can still make it
		says[5] = beyond ? 2 : 1;
		run(12 * S);
		CHECK(c.wait.reply(want, 5) == (beyond ? PASSED : NO_HOPE) && c.wait.wide());	// no hope near by: everyone is pulled from
		CHECK(c.state.held() && c.computing.allreduce() == 0 && !io.logged("a dead end"));
		CHECK(!io.logged("WRONG"));
	}
}

// Pull: a node is silent once two of its answers in a row are missing: asked again and that answer overdue too, and so
// still once asked a third time (it is asked again as soon as it is overdue: the nodes asked first must not have to
// fall due in one tick to be silent together); an answer ends it
void test_silent()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);
	NodeRequest c;
	const uint64_t t = 10 * S, q = ms_ns(set.quiet_ms);
	ProtocolTest::clock(n).event_at(t);
	CHECK(!c.asked.silent(1, n.clock(), n.set));
	ProtocolTest::pulled_at(c.asked)[1] = t - q;	// asked once, overdue: one answer missing
	ProtocolTest::asked(c.asked)[1].unanswered = 0;
	CHECK(c.asked.overdue(1, n.clock(), n.set) && !c.asked.silent(1, n.clock(), n.set));
	ProtocolTest::pulled_at(c.asked)[1] = t;	// asked again
	ProtocolTest::asked(c.asked)[1].unanswered = 1;
	CHECK(!c.asked.silent(1, n.clock(), n.set));
	ProtocolTest::clock(n).event_at(t + 2 * q);	// that one overdue too
	CHECK(c.asked.silent(1, n.clock(), n.set));
	ProtocolTest::pulled_at(c.asked)[1] = n.clock().now();	// asked a third time: still silent
	ProtocolTest::asked(c.asked)[1].unanswered = 2;
	CHECK(!c.asked.overdue(1, n.clock(), n.set) && c.asked.silent(1, n.clock(), n.set));
	ProtocolTest::pulled_at(c.asked).erase(1);	// it answered
	ProtocolTest::asked(c.asked)[1].unanswered = 0;
	CHECK(!c.asked.silent(1, n.clock(), n.set));
}

// Follow the attempt: a value of an earlier attempt is not taken (the node that sent it drops its state when it hears
// of this attempt); one of this attempt is, and a greater attempt is taken
void test_old_attempt_values()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// shard 0: stage 0, with shard 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	uint64_t t = 2 * S;
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(++t, request_msg(q, make_attempt(2, -1), 2 * lay.N));
	const NodeRequest &c = n.requests().at(1);
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3 });
	CHECK(c.computing.on() && c.computing.step() == 0 && c.computing.allreduce() == 0);
	auto partial = [&](uint64_t attempt) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
		set_name(m.h, ValueName{ V_PARTIAL, 0, 1, 0 });
		m.h.attempt = attempt;
		m.h.aux2 = 6;	// the last stage has done step 5, says the sender
		m.h.src = 5;
		m.data = { 4 };
		n.message(++t, std::move(m));
	};
	partial(make_attempt(1, -1));
	CHECK(io.sums.empty() && c.computing.allreduce() == 0 && c.peers.top_told() == -1 && c.attempt == make_attempt(2, -1));
	partial(make_attempt(2, -1));
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 1 && io.sums[0][0] == 7 && c.computing.allreduce() == -1 && c.peers.top_told() == 5);
	partial(make_attempt(3, -1));		// a greater attempt: taken, step 0 computed again from the empty state
	CHECK(c.attempt == make_attempt(3, -1) && c.state.held() && c.state.done() == -1 && c.computing.on() && c.computing.step() == 0 && c.peers.top_told() == 5);
	CHECK(!io.logged("WRONG"));
}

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
	start_request(n, 2 * S, q);
	n.tick(12 * S);
	CHECK(n.requests().count(1) && n.requests().at(1).clients.age(n.clock().now()) == 10);
	// a node heard from the client 100 s before its message: the request lives until 802 s
	auto from_node = [&](uint64_t t, uint32_t req_id, uint16_t age) {
		Msg m = make_msg((uint16_t)K_PULL, req_id, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.h.age = age;
		m.data = pack_names({ ValueName{ V_REQ, 0, 0, 0 } });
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

// The nodes of a shard that push what they compute: the `pushers` lowest numbered of those there
// whose records say a state; any node while its pushes are not arriving
void test_pusher()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// shard 0; node 0 is on shard 0 too
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	start_request(n, 2 * S, q);
	const NodeRequest &c = n.requests().at(1);
	uint32_t counter = 0;
	auto told = [&](uint64_t t, bool usable) {
		NodeRecord r;
		r.shard = 0;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, usable ? -1 : NO_STATE } };
		n.message(t, record_msg(r, 0));
	};
	CHECK(pushes_by_record(n, c));		// nobody before it
	told(3 * S, true);
	CHECK(!pushes_by_record(n, c));
	told(4 * S, false);
	CHECK(pushes_by_record(n, c));		// node 0 has no state
	told(6 * S, true);
	ProtocolTest::client_heard(n, 1, 6 * S);
	n.tick(6 * S + 1);
	CHECK(!pushes_by_record(n, c));
	ProtocolTest::client_heard(n, 1, 11 * S);
	n.tick(11 * S);
	CHECK(pushes_by_record(n, c));		// silent for gone_ms: not there
	told(12 * S, true);
	CHECK(!pushes_by_record(n, c));
	set.pushers = 2;
	CHECK(pushes_by_record(n, c));
	set.pushers = 0;
	CHECK(!pushes_by_record(n, c));
}

// What a node's record tells of a request is its progress on the shard it is on. Once its record has
// another version (it has moved or restarted: its state is gone), that progress counts no more, on its old
// shard or its new one; its record at the new version tells how far it is there. The step the last stage has done
// stays all the same: the node did it.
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
	start_request(n, 2 * S, q);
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
	told(3 * S, 1, 1, v, { RequestStatus{ 1, 5 } });	// node 1 on shard 1, through step 5
	told(3 * S, 3, 1, v, { RequestStatus{ 1, 2 } });	// node 3 on shard 1 too
	told(3 * S, 6, 2, v, { RequestStatus{ 1, 3 } });	// node 6 on shard 2, through step 3
	const ValueName hidden{ V_HIDDEN, 0, 1, 4 };			// stage 1's output of step 4
	CHECK(n.top(c) == 3 && !n.pulling().made(c, hidden) && pushes_by_record(n, c));
	// node 1 has moved to shard 3, node 3 to this node's shard: their new records passed on by node 2
	n.message(4 * S, passed_on_msg({ { 1, 3, true, v + 1 }, { 3, 0, true, v + 1 } }, 2));
	CHECK(n.top(c) == 3 && !n.pulling().made(c, hidden) && pushes_by_record(n, c));
	// node 6 has restarted: its record does not tell of the request, and what it said is forgotten; the last stage
	// did step 3 all the same
	told(5 * S, 6, 2, (uint64_t)2 << 32, {});
	CHECK(!c.peers.of(6) && n.top(c) == 3 && !n.pulling().made(c, hidden));
	// node 1's own record at its new version: through step 4 on shard 3
	told(6 * S, 1, 3, v + 1, { RequestStatus{ 1, 4 } });
	CHECK(n.top(c) == 4 && n.pulling().made(c, hidden));
}

// An input that does not fit the state (a position other than the state's) is logged once and dropped,
// to be pulled again; not logged on every tick
void test_wrong_input_dropped()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 6, io, io);	// shard 2: stage 1
	n.start(1 * S, 1, lay.stores[6]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	start_request(n, 2 * S, q);
	WireWriter w;	// stage 0's output of step 0: M, last, the token, the bytes
	w.put<int32_t>(1);
	w.put<int32_t>(7);
	w.put<int32_t>(5);
	w.put<int32_t>(0);
	Msg m = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
	set_name(m.h, ValueName{ V_HIDDEN, 0, 0, 0 });
	m.h.attempt = make_attempt(1, -1);
	m.h.src = 0;
	m.h.pos = 3;		// the state is at position 0
	m.h.T = 1;
	m.data = w.d;
	n.message(2 * S, std::move(m));
	for (uint64_t t = 2 * S; t < 3 * S; t += n.tick_ns())
		n.tick(t);
	int wrong = 0;
	for (const std::string &l : io.lines)
		wrong += l.find("WRONG") != std::string::npos;
	const NodeRequest &c = n.requests().at(1);
	CHECK(wrong == 1 && !c.kept.has(ValueName{ V_HIDDEN, 0, 0, 0 }) && !c.computing.on() && io.jobs.empty());
}

// The compute side is told whether the request's next step is of as many tokens (StepJob::again), so that it
// builds a step's graphs to be kept only when they are to be run again. Stage 0 has it from the request's
// steps, the next stage from its input's header (AGAIN), as the stage before was told. A prompt of 25
// tokens in chunks of 8 is cut 8, 8, 7, 2; then two generated tokens' steps, the last followed by none.
void test_steps_again()
{
	const std::vector<bool> want = { true, false, false, false, true, false };
	CHECK(RequestSteps(25, 8).M() == 4 && RequestSteps(25, 8).T(2) == 7);
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	set.chunks_in_flight = 4;	// the last stage tells stage 0 nothing here: all four chunks in flight
	FakeIo io, io1;
	Node n(lay, default_link, set, 4, io, io);	// shard 0: stage 0
	Node n1(lay, default_link, set, 6, io1, io1);	// shard 2: stage 1, of the same rank
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	n1.start(1 * S, 1, lay.stores[6]);
	n1.loaded(1 * S + 1, n1.membership().load_epoch(), true);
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
	start_request(n, ++t, q);
	start_request(n1, ++t, q);
	for (int32_t step = 0; step < 6; step++) {
		const NodeRequest &c = n.requests().at(1);
		if (step >= 4) {	// a generated token's step: the token of the step before, from the last stage
			Msg tk = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
			set_name(tk.h, ValueName{ V_TOKEN, 0, 0, step - 1 });
			tk.h.attempt = make_attempt(1, -1);
			tk.h.aux2 = 1;
			tk.h.src = 6;
			tk.data.resize(4);
			const int32_t tok = 9;
			memcpy(tk.data.data(), &tok, 4);
			n.message(++t, std::move(tk));
		}
		CHECK(c.computing.on() && c.computing.step() == step);
		StepResult d;
		d.hidden = { 1 };
		n.done(++t, n.membership().load_epoch(), 1, c.state.version(), step, std::move(d));
	}
	CHECK(io.jobs.size() == 6 && io.again == want);
	// what it handed on: AGAIN as it was told, each one datagram, once (no parity); given to node 6, which is told
	// the same
	int handed = 0;
	for (const auto &[x, m] : io.out)
		if (x == 6 && m.h.type == K_VALUE && value_name(m.h).kind == V_HIDDEN) {
			const int32_t step = value_name(m.h).step;
			CHECK(step == handed && ((m.h.flags & AGAIN) != 0) == want[step]);
			handed++;
			n1.message(++t, Msg(m));
			const NodeRequest &c1 = n1.requests().at(1);
			CHECK(c1.computing.on() && c1.computing.step() == step);
			n1.done(++t, n1.membership().load_epoch(), 1, c1.state.version(), step, StepResult{});
		}
	CHECK(handed == 6 && io1.again == want);
	CHECK(!io.logged("WRONG") && !io1.logged("WRONG"));
}

// A node with no state takes none before it has heard where the request is (Node::hold): known only by a value of the
// stage before, and by the request its client gave it in answer to a pull, its evidence is empty, and would put its
// shard's front at the empty state (computing from there would make again what was made). Its client's poll tells it
// where the request is: the common checkpoint at step 4, which node 2 holds of its shard, the tokens of steps 0 to 4
// collected, the first stage at step 5. Its shard must make step 5 (the last stage's), from step 4's state, in no
// memory: it must start over (Due), from the checkpoint, which it pulls of node 2. Node 6 is on shard 2, of the last
// stage.
void test_nothing_concluded_before_heard()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 6, io, io);
	n.start(1 * S, 1, lay.stores[6]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	uint64_t t = 2 * S;
	WireWriter w;	// stage 0's output of step 5: M, last, the token, the bytes
	w.put<int32_t>(1);
	w.put<int32_t>(7);
	w.put<int32_t>(5);
	w.put<int32_t>(0);
	Msg h = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
	set_name(h.h, ValueName{ V_HIDDEN, 0, 0, 5 });
	h.h.attempt = make_attempt(1, -1);
	h.h.src = 0;
	h.h.T = 1;
	h.data = w.d;
	n.message(++t, std::move(h));
	Request q;
	q.n_gen = 8;
	q.prompt.assign(20, 5);
	n.message(++t, request_msg(q, make_attempt(1, -1), lay.N));	// its client's answer to its pull of the request
	for (int k = 0; k < 30; k++)
		n.tick(t += 100 * MS);
	const NodeRequest &c = n.requests().at(1);
	CHECK(c.shape.has_request() && c.shape.last() == 7);
	CHECK(!c.state.held());
	CHECK(!c.recovery.must_start_over());
	CHECK(c.recovery.state_source().step == NO_STATE && io.jobs.empty() && io.reads.empty() && io.restores == 0);
	Msg p = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
	p.h.attempt = make_attempt(1, -1);
	p.h.src = lay.N;
	set_poll(p.h, Poll{ 2, 4, 5, false });
	PollData pd;
	pd.holders = { { 4, 2 } };
	pd.stages = { { 5, 5 }, { 4, 4 } };
	p.data = pack_poll(pd);
	io.out.clear();
	n.message(++t, std::move(p));
	CHECK(c.recovery.must_start_over() && c.recovery.start_state() == 4 && c.recovery.state_source().step == 4 && c.recovery.state_source().kind == StateSource::PULLED_CHECKPOINT &&
	      fetching(n, c) && !c.state.held());
	const ValueName x4{ V_CHECKPOINT, 0, 2, 4 };
	bool pulled = false;
	for (int k = 0; k < 30 && !pulled; k++) {
		n.tick(t += 100 * MS);
		for (const auto &[x, m] : io.out) {
			std::vector<ValueName> names;
			pulled = pulled || (x == 2 && m.h.type == K_PULL && unpack_names(m.data, names) && names == std::vector<ValueName>{ x4 });
		}
	}
	CHECK(pulled && io.jobs.empty() && !c.state.held());
	CHECK(!io.logged("WRONG"));
}

// A node does not step while another shard must start over (the hold rule's NoShardMustStartOver): the steps it would
// make come before what that shard makes again. Node 4 (shard 0, of stage 0) computes step 0 of a prompt of four
// chunks; node 5's record says shard 1, the other shard of its stage, must start over from the empty state: step 1
// waits until a record of node 5 says it no longer must.
void test_no_step_while_a_shard_must_start_over()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	set.chunks_in_flight = 4;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	uint64_t t = 2 * S;
	Request q;
	q.n_gen = 3;
	q.chunk_len = 8;
	q.prompt.assign(25, 5);
	start_request(n, ++t, q);
	const NodeRequest &c = n.requests().at(1);
	CHECK(c.computing.on() && c.computing.step() == 0);
	uint32_t counter = 0;
	auto told = [&](bool due) {	// node 5's record: with no state, its shard to start over from the empty state; or at step 0
		NodeRecord r;
		r.shard = 1;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { due ? RequestStatus{ 1, NO_STATE, -1, true } : RequestStatus{ 1, 0 } };
		n.message(++t, record_msg(r, 5));
	};
	told(true);
	StepResult d;
	d.hidden = { 1 };
	n.done(++t, n.membership().load_epoch(), 1, c.state.version(), 0, std::move(d));
	for (int k = 0; k < 10; k++) {
		ProtocolTest::client_heard(n, 1, t);
		n.tick(t += 100 * MS);
	}
	CHECK(c.state.done() == 0 && !c.computing.on() && io.jobs.size() == 1);
	told(false);
	n.tick(t += 100 * MS);
	CHECK(c.computing.on() && c.computing.step() == 1 && io.jobs.size() == 2);
	CHECK(!io.logged("WRONG"));
}

// Its stage's output that is needed and that no node there has (every node there that can have it asked, none has it:
// StateRecovery::absent) a node makes again. Its shard must make the step (MustMake), from the newest state before it
// that can be had (the empty state: there is no checkpoint), not in its memory: it must start over (Due). It takes that
// state, the values it has staying, and makes the steps up to the one it lacks; the step after, whose output it has, it
// does not make again. Node 4 (shard 0, of stage 0) made steps 0 to 2 of a prompt of three chunks, and lost its output
// of step 1; node 6 (shard 2, of stage 1), which takes it, has it not either.
void test_start_over_when_outputs_held_by_none()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	set.chunks_in_flight = 4;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	uint64_t t = 2 * S;
	const ValueName out1{ V_HIDDEN, 0, 0, 1 };
	uint32_t counter = 0;
	auto told = [&](bool no) {	// node 6's record, with no state; or its answer to a pull of out1: it has it not
		NodeRecord r;
		r.shard = 2;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, NO_STATE } };
		Msg m = record_msg(r, 6, no ? REC_NO : REC_PERIODIC);
		m.h.req_id = 1;
		m.data = pack_record(r, no ? std::vector<ValueName>{ out1 } : std::vector<ValueName>{});
		n.message(t, std::move(m));
	};
	told(false);
	Request q;
	q.n_gen = 1;
	q.chunk_len = 8;
	q.prompt.assign(24, 5);
	start_request(n, ++t, q);
	NodeRequest &c = ProtocolTest::requests(n).at(1);
	auto done = [&](int32_t step) {
		CHECK(c.computing.on() && c.computing.step() == step);
		StepResult d;
		d.hidden = { 1 };
		n.done(++t, n.membership().load_epoch(), 1, c.state.version(), step, std::move(d));
	};
	for (int32_t step = 0; step < 3; step++)
		done(step);
	CHECK(c.state.done() == 2 && c.kept.has(out1) && io.jobs.size() == 3 && c.recovery.outputs_to_pull().empty());
	c.kept.drop_matching([&](const ValueName &v, const Value &) { return v == out1; }, 1);
	auto tick = [&] {	// node 6 tells its record every second, and answers a pull of out1 at once
		io.out.clear();
		ProtocolTest::client_heard(n, 1, t);
		n.tick(t);
		for (const auto &[x, m] : std::vector<std::pair<int, Msg>>(io.out)) {
			std::vector<ValueName> names;
			if (x == 6 && m.h.type == K_PULL && unpack_names(m.data, names) && std::count(names.begin(), names.end(), out1))
				told(true);
		}
		if (t % S < 100 * MS)
			told(false);
		t += 100 * MS;
	};
	tick();
	CHECK(c.recovery.outputs_to_pull() == std::vector<int32_t>{ 1 } && c.recovery.outputs_held_by_none().empty() && c.state.done() == 2);
	for (int k = 0; k < 100 && c.recovery.outputs_held_by_none().empty(); k++)
		tick();
	CHECK(c.recovery.outputs_held_by_none() == std::set<int32_t>{ 1 });
	CHECK(io.logged("no node there has its stage's output of step 1"));
	CHECK(c.state.done() == 2 && io.jobs.size() == 3);
	tick();
	CHECK(c.recovery.must_start_over() && c.recovery.start_state() == -1 && c.state.held() && c.computing.on() && c.computing.step() == 0);
	CHECK(io.jobs.size() == 4 && c.kept.has(ValueName{ V_HIDDEN, 0, 0, 0 }) && c.kept.has(ValueName{ V_HIDDEN, 0, 0, 2 }));
	done(0);
	done(1);
	tick();
	CHECK(c.recovery.outputs_held_by_none().empty() && !c.recovery.must_start_over() && c.state.done() == 1 && !c.computing.on() && io.jobs.size() == 5);
	CHECK(c.kept.has(out1) && c.kept.has(ValueName{ V_HIDDEN, 0, 0, 2 }));
	CHECK(!io.logged("WRONG"));
}

// A node of the last stage holds what it made of the steps whose tokens are collected, as any stage does: told that a
// shard of its stage uses the values after the empty state (a poll made of records a period old says so), it finds
// those steps held (it has done them, and keeps what it made while it is needed), and goes on; it does not start over.
// That none holds a value is concluded only once the nodes that can have it were asked. Node 2 (shard 2, of the last
// stage) makes steps 0 and 1 of a prompt of three chunks (they give no token: the tokens collected are those before
// step 2); the poll says its stage's least step used after is the empty state.
void test_last_stage_holds_steps_before_collected()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 2, io, io);
	n.start(1 * S, 1, lay.stores[2]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	uint64_t t = 2 * S;
	Request q;
	q.n_gen = 4;
	q.chunk_len = 8;
	q.prompt.assign(24, 5);
	start_request(n, ++t, q);
	NodeRequest &c = ProtocolTest::requests(n).at(1);
	auto input = [&](int32_t step) {	// stage 0's output of the step: M, last, the chunk's tokens, the bytes (none)
		WireWriter w;
		w.put<int32_t>(3);
		w.put<int32_t>(5);
		for (int k = 0; k < 8; k++)
			w.put<int32_t>(5);
		Msg h = make_msg((uint16_t)K_VALUE, 1, (uint32_t)step, 8 * step, 8);
		set_name(h.h, ValueName{ V_HIDDEN, 0, 0, step });
		h.h.attempt = make_attempt(1, -1);
		h.h.src = 0;
		h.h.T = 8;
		h.data = w.d;
		n.message(++t, std::move(h));
	};
	auto done = [&](int32_t step) {	// the head's input it hands on, then the step done
		CHECK(c.computing.on() && c.computing.step() == step);
		n.hidden_out(++t, n.membership().load_epoch(), 1, c.state.version(), step, { 1 });
		StepResult d;
		d.hidden = { 1 };
		n.done(++t, n.membership().load_epoch(), 1, c.state.version(), step, std::move(d));
	};
	for (int32_t step = 0; step < 2; step++) {
		input(step);
		done(step);
	}
	CHECK(c.state.done() == 1 && c.kept.has(ValueName{ V_HIDDEN, 0, 1, 0 }) && c.kept.has(ValueName{ V_HIDDEN, 0, 1, 1 }));
	Msg p = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
	p.h.attempt = make_attempt(1, -1);
	p.h.src = lay.N;
	set_poll(p.h, Poll{ 1, -1, 2, false });
	PollData pd;
	pd.stages = { { 1, 2 }, { -1, 1 } };
	p.data = pack_poll(pd);
	n.message(++t, std::move(p));
	for (int k = 0; k < 20; k++) {
		ProtocolTest::client_heard(n, 1, t);
		n.tick(t += 100 * MS);
	}
	CHECK(!c.recovery.must_start_over() && c.recovery.outputs_to_pull().empty());
	CHECK(c.state.done() == 1 && !io.logged("starts from the empty state"));
	CHECK(!io.logged("WRONG"));
}

// ... and once a shard of its stage uses a step whose output it no longer holds, and every node of the stage there says
// it has not either, its shard must make the step again, from the empty state (no checkpoint), in no memory: it must
// start over, the values it has staying. Node 2 made steps 0 and 1 and lost its output of step 0; node 3 (shard 3, of
// the last stage), new on its shard, holds the empty state and must make its steps from it, and has not that output.
void test_last_stage_starts_over_when_outputs_held_by_none()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 2, io, io);
	n.start(1 * S, 1, lay.stores[2]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	uint64_t t = 2 * S;
	const ValueName out0{ V_HIDDEN, 0, 1, 0 }, out1{ V_HIDDEN, 0, 1, 1 };
	uint32_t counter = 0;
	auto told = [&](bool no) {	// node 3's record: it holds the empty state, and must make its steps from it; or its
					// answer to a pull of out0: it has it not
		NodeRecord r;
		r.shard = 3;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, -1, -1 } };
		Msg m = record_msg(r, 3, no ? REC_NO : REC_PERIODIC);
		m.h.req_id = 1;
		m.data = pack_record(r, no ? std::vector<ValueName>{ out0 } : std::vector<ValueName>{});
		n.message(t, std::move(m));
	};
	Request q;
	q.n_gen = 4;
	q.chunk_len = 8;
	q.prompt.assign(24, 5);
	start_request(n, ++t, q);
	told(false);	// a record does not start a request: told once the request is here
	NodeRequest &c = ProtocolTest::requests(n).at(1);
	auto input = [&](int32_t step) {	// stage 0's output of the step: M, last, the chunk's tokens, the bytes (none)
		WireWriter w;
		w.put<int32_t>(3);
		w.put<int32_t>(5);
		for (int k = 0; k < 8; k++)
			w.put<int32_t>(5);
		Msg h = make_msg((uint16_t)K_VALUE, 1, (uint32_t)step, 8 * step, 8);
		set_name(h.h, ValueName{ V_HIDDEN, 0, 0, step });
		h.h.attempt = make_attempt(1, -1);
		h.h.src = 0;
		h.h.T = 8;
		h.data = w.d;
		n.message(++t, std::move(h));
	};
	auto done = [&](int32_t step) {
		CHECK(c.computing.on() && c.computing.step() == step);
		n.hidden_out(++t, n.membership().load_epoch(), 1, c.state.version(), step, { 1 });
		StepResult d;
		d.hidden = { 1 };
		n.done(++t, n.membership().load_epoch(), 1, c.state.version(), step, std::move(d));
	};
	for (int32_t step = 0; step < 2; step++) {
		input(step);
		done(step);
	}
	CHECK(c.state.done() == 1 && c.kept.has(out0) && c.kept.has(out1) && c.recovery.outputs_to_pull().empty());
	c.kept.drop_matching([&](const ValueName &v, const Value &) { return v == out0; }, 0);
	auto tick = [&] {	// node 3 tells its record every second, and answers a pull of out0 at once
		io.out.clear();
		ProtocolTest::client_heard(n, 1, t);
		n.tick(t);
		for (const auto &[x, m] : std::vector<std::pair<int, Msg>>(io.out)) {
			std::vector<ValueName> names;
			if (x == 3 && m.h.type == K_PULL && unpack_names(m.data, names) && std::count(names.begin(), names.end(), out0))
				told(true);
		}
		if (t % S < 100 * MS)
			told(false);
		t += 100 * MS;
	};
	tick();
	CHECK(c.recovery.outputs_to_pull() == std::vector<int32_t>{ 0 } && c.recovery.outputs_held_by_none().empty());
	CHECK(c.state.done() == 1 && !c.recovery.must_start_over());
	for (int k = 0; k < 100 && c.recovery.outputs_held_by_none().empty(); k++)
		tick();
	CHECK(c.recovery.outputs_held_by_none() == std::set<int32_t>{ 0 });
	CHECK(io.logged("no node there has its stage's output of step 0"));
	tick();
	CHECK(c.recovery.must_start_over() && c.recovery.start_state() == -1);
	CHECK(c.state.held() && c.state.done() == -1 && c.kept.has(out1));
	CHECK(!io.logged("WRONG"));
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

// Stay on one shard: a shard that could not be loaded sends the node back to its home shard, to load its own; an answer
// of a read since replaced does nothing
void test_load_failed()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Msg a = assign_msg(2, n.membership().version(), 8, {});
	a.h.pos = 2;			// fetched from node 2
	n.message(2 * S, std::move(a));
	CHECK(n.membership().shard() == 2 && !n.membership().ready() && io.loads == 2);
	const uint32_t load_epoch = n.membership().load_epoch();
	n.loaded(3 * S, load_epoch, false);
	CHECK(n.membership().shard() == 0 && !n.membership().ready() && io.loads == 3 && n.membership().load_epoch() != load_epoch && io.logged("could not load shard 2"));
	n.loaded(4 * S, load_epoch, true);	// the read replaced
	CHECK(!n.membership().ready());
	n.loaded(5 * S, n.membership().load_epoch(), true);
	CHECK(n.membership().ready() && n.membership().shard() == 0);
	n.loaded(6 * S, n.membership().load_epoch(), false);	// on its home shard: it stays
	CHECK(n.membership().shard() == 0 && io.loads == 3);
}

// A node on another shard, ready, told that the shard cannot be computed there after all (a shard of stage 0 whose
// rows of the tables none of the nodes that hold them gave: runtime/node/rows.h): back to its home shard, as when its
// load failed; the client, seeing the shard without it, assigns another
void test_cannot_compute()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	n.message(2 * S, assign_msg(1, n.membership().version(), 8, {}));
	n.loaded(3 * S, n.membership().load_epoch(), true);
	CHECK(n.membership().shard() == 1 && n.membership().ready() && io.loads == 2);
	const uint64_t v = n.membership().version();
	const uint32_t e = n.membership().load_epoch();
	n.loaded(4 * S, e, false);
	CHECK(n.membership().shard() == 0 && !n.membership().ready() && io.loads == 3 && n.membership().version() > v && n.membership().load_epoch() != e);
	CHECK(io.logged("could not load shard 1 (it cannot be computed here)"));
	n.loaded(5 * S, e, false);	// another request's step said so too: of the load before, dropped
	CHECK(n.membership().shard() == 0 && io.loads == 3);
}

// Stay on one shard: a node whose home shard could not be loaded (its memory empty) stays on it, and loads it again
// after a while; then again, while it cannot
void test_home_load_failed()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// home shard 0
	n.start(1 * S, 1, lay.stores[4]);
	CHECK(io.loads == 1);
	n.loaded(2 * S, n.membership().load_epoch(), false);
	CHECK(n.membership().shard() == 0 && !n.membership().ready() && io.loads == 1 && io.logged("could not load shard 0"));
	uint64_t t = 2 * S;
	for (; t < 12 * S && io.loads == 1; t += n.tick_ns())
		n.tick(t);
	const uint64_t retry = ms_ns(set.load_retry_ms);	// the tick after load_retry_ms, then one more
	CHECK(io.loads == 2 && t > 2 * S + retry && t <= 2 * S + retry + 2 * n.tick_ns() && io.logged("loads shard 0 again"));
	CHECK(n.membership().shard() == 0 && !n.membership().ready());
	n.loaded(t, n.membership().load_epoch(), false);
	for (const uint64_t from = t; t < from + 10 * S && io.loads == 2; t += n.tick_ns())
		n.tick(t);
	CHECK(io.loads == 3 && n.membership().shard() == 0 && !n.membership().ready());
	n.loaded(t, n.membership().load_epoch(), true);
	CHECK(n.membership().ready() && n.membership().shard() == 0);
	for (const uint64_t from = t; t < from + 20 * S; t += n.tick_ns())
		n.tick(t);
	CHECK(io.loads == 3);
	// assigned to another shard meanwhile: it loads that one, not its home shard again
	FakeIo io2;
	Node m(lay, default_link, set, 4, io2, io2);
	m.start(1 * S, 1, lay.stores[4]);
	m.loaded(2 * S, m.membership().load_epoch(), false);
	m.message(3 * S, assign_msg(1, m.membership().version(), 8, {}));
	CHECK(m.membership().shard() == 1 && io2.loads == 2);
	for (t = 3 * S; t < 20 * S; t += m.tick_ns())
		m.tick(t);
	CHECK(m.membership().shard() == 1 && io2.loads == 2);
}

// ask_neighbours, a node's side: a client's poll that asks of nodes has the answer tell of each when this node last
// heard from it (directly or through others) and its record as the directory has it, with its part of the polled
// request; of one never heard from, -1 and no part; not of the node itself, nor of one that is no node
void test_heard_of()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(lay, default_link, set, 2, io, io);
	n.start(1 * S, 1, lay.stores[2]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	auto poll = [&](uint64_t t, const std::vector<int> &about) {
		Msg m = make_msg((uint16_t)K_POLL, 1, 0, -1, 0);
		m.h.src = 8;
		m.h.step = 5;
		m.h.attempt = make_attempt(1, -1);
		if (!about.empty())
			m.data = pack_poll(PollData{ -1, 0, {}, about, {}, {}, {} });
		io.out.clear();
		n.message(t, std::move(m));
		NodeRecord r;
		std::vector<ValueName> names;
		int answers = 0;
		for (const auto &[to, a] : io.out)
			if (to == 8 && a.h.type == K_RECORD && (a.h.flags & ~HEARD) == REC_POLL && a.h.step == 5) {
				CHECK(unpack_record(a.data, r, names));
				answers++;
			}
		CHECK(answers == 1);
		return r;
	};
	CHECK(poll(2 * S, {}).heard.empty());	// the request is known from now on
	NodeRecord r3;
	r3.shard = 3;
	r3.ready = true;
	r3.version = (uint64_t)3 << 32 | 2;
	r3.counter = 7;
	r3.requests = { RequestStatus{ 1, 4 } };
	n.message(2 * S + 100 * MS, record_msg(r3, 3));
	const NodeRecord r = poll(2 * S + 400 * MS, { 3, 5, 2, 99, -1 });
	CHECK(r.heard.size() == 2);
	const NeighbourReport &h = r.heard[0];
	CHECK(h.node == 3 && h.ago_ms == 300 && h.shard == 3 && h.ready && h.version == r3.version && h.counter == 7);
	CHECK(h.has_said && h.said.done == 4);
	CHECK(r.heard[1].node == 5 && r.heard[1].ago_ms == -1 && r.heard[1].version == 0 && !r.heard[1].has_said);
	// a node that has not run for two poll periods (its last tick at 3 s, then nothing until 10 s) handles what waited
	// for it as if it had just come: for gone_ms it says it heard from nobody, then again how long ago it did
	n.tick(3 * S);
	n.message(10 * S, record_msg(r3, 3));
	CHECK(poll(10 * S + 400 * MS, { 3 }).heard.at(0).ago_ms == -1);
	for (int t = 11; t <= 14; t++)
		n.tick(t * S);
	CHECK(poll(14 * S, { 3 }).heard.at(0).ago_ms == -1);	// 4 s after: not yet
	n.message(14 * S + 100 * MS, record_msg(r3, 3));
	CHECK(poll(14 * S + 400 * MS, { 3 }).heard.at(0).ago_ms == 300);
}
