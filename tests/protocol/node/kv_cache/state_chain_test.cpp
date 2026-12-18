// Tests of the state chain (protocol/node/kv_cache/state_chain.h): where a node's state starts from, following the attempt.
#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

// Get: where a node with no state takes it from, the attempt's start (start_source): in an attempt from -1
// the empty state, its own; else its shard's checkpoint of the start, its own if its storage holds it (written or not),
// else pulled from the holders, the directory's (on its shard, its storers) and those its client told it, until every
// holder there has said it has not (a dead end: its record says it cannot go on). Never another step's. A node with a
// state takes nothing. Its record says which checkpoints its storage holds, and whether written.
void test_checkpoint_sources()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// home shard 0
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	uint64_t t = 2 * S;
	auto poll = [&](uint64_t attempt, int32_t common, int32_t last, const std::vector<int> &holders) {
		Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 8;
		encode(m, PollMsg{ 1, common, attempt_start(attempt), last, false, PollData{ -1, 0, {}, {}, holders } });
		n.message(++t, std::move(m));
	};
	auto said = [&]() { return n.own_record().record(true, 1).requests.at(0); };
	poll(make_attempt(1, -1), -1, -1, {});
	NodeRequest &c = ProtocolTest::requests(n).at(1);
	CHECK(c.state.held() && c.state.done() == -1);
	// the empty state, in an attempt from -1: its own
	n.lost(++t, n.membership().load_epoch(), 1, c.state.version());
	CHECK(start_source(n, c).step == -1 && start_source(n, c).own && said().usable);
	// an attempt from 4: the client tells holders of X(0, 4), nodes 5 and 6; the last stage at 9
	poll(make_attempt(2, 4), 4, 9, { 5, 6 });
	CHECK(c.peers.top_told() == 9 && c.recovery.told() == (std::vector<int>{ 5, 6 }));
	CHECK(start_source(n, c).step == 4 && !start_source(n, c).own && fetching(n, c) && said().usable);
	const std::vector<int> h4 = c.recovery.holders(ValueName{ V_CHECKPOINT, 0, 0, 4 }, n.membership().facts(), 4);
	CHECK(std::count(h4.begin(), h4.end(), 5) == 1 && std::count(h4.begin(), h4.end(), 6) == 1);
	// every holder there said it has not: a dead end, and it cannot go on
	ProtocolTest::stuck(c.wait) = true;
	CHECK(fetching(n, c) && !said().usable);
	ProtocolTest::stuck(c.wait) = false;
	// one of its own, of another step: not taken; of the start: taken, written or not, and said written once written
	ProtocolTest::checkpoints(n).keep(1, 0, 6, { 1, 2 });
	CHECK(start_source(n, c).step == 4 && !start_source(n, c).own);
	ProtocolTest::checkpoints(n).keep(1, 0, 4, { 1, 2 });
	CHECK(n.own_record().record(true, 1).checkpoints == (std::vector<CheckpointEntry>{ { 1, 0, 4, false }, { 1, 0, 6, false } }));
	n.checkpoint_written(++t, 1, 0, 4);
	CHECK(n.own_record().record(true, 1).checkpoints == (std::vector<CheckpointEntry>{ { 1, 0, 4, true }, { 1, 0, 6, false } }));
	CHECK(start_source(n, c).step == 4 && start_source(n, c).own && !fetching(n, c) && said().usable);
	// a state, usable or not: nothing to take
	ProtocolTest::held(c.state) = true;
	ProtocolTest::done(c.state) = 5;
	CHECK(start_source(n, c).step == NO_STATE && !fetching(n, c));
	ProtocolTest::held(c.state) = false;
	// a new attempt: the list goes, and the last stage's step is the start
	poll(make_attempt(3, 4), 4, -1, {});
	CHECK(c.recovery.told().empty() && c.peers.top_told() == 4);
	CHECK(!io.logged("WRONG"));
}

// A quiet holder, The start: shard 3's checkpoints are on node 3 alone, which answers until 2 s (heard at 1.5 s), when
// the common checkpoint is 8. Shard 2's nodes cannot go on from 5 s: the start would be step 8 with node 3 there and the
// empty state without it, so the recomputation waits for node 3, gone at 6 s, and starts from the empty state (not
// from step 8 at 5 s, which nobody but node 3 holds).
void test_quiet_giver()
{
	Scene s(2, 40);
	s.set.checkpoint_every = 8;
	s.tokens(1 * S + 1, 9);
	auto with_checkpoints = [&](std::map<int, NodeRecord> who) {
		for (int n = 0; n < 4; n++)
			if (who.count(n))
				who[n].checkpoints = { CheckpointEntry{ 1, n, 0 }, CheckpointEntry{ 1, n, 8 } };
		return who;
	};
	auto who = s.all();
	s.period(2 * S, with_checkpoints(who));
	CHECK(s.c.common() == 8);
	who.erase(3);
	for (int t = 3; t <= 4; t++)
		s.period(t * S, with_checkpoints(who));
	who[2] = s.rec(2, false, make_attempt(1, -1), 10);
	who[6] = s.rec(6, false, make_attempt(1, -1), 10);
	s.period(5 * S, with_checkpoints(who));
	CHECK(s.c.counts().recomputations.empty() && s.c.common() == 8);
	s.period(6 * S, with_checkpoints(who));
	CHECK(s.c.counts().recomputations.size() == 1 && s.c.attempt() == make_attempt(2, -1));
}

// What the first step from the attempt's start needs, asked of while the shard loads (NodeRequest::
// first_step_missing; the integrated model's NodeCanGoOn of a node with no state): node 4 loads shard 0 (stage 0,
// rank 0) in an attempt from the empty state; shard 1's nodes (1, 5) are beyond step 0 and keep none of it. Node 4
// asks of shard 1's partial sum of step 0's first all-reduce, whole and as its slice of rank 0: whether that all-reduce
// goes in slices only its computing tells. Nobody holding either, a dead end: its record says it cannot go on before
// its shard is loaded (and its client recomputes). Node 0 (shard 0) holding one of them, the slice of the sum (an
// all-reduce in slices leaves every slice of its sum on every node of its stage) or the sum whole: no dead end.
void test_first_step_while_loading()
{
	for (int mode = 0; mode < 3; mode++) {	// 0: nobody holds it; 1: node 0 has the slice; 2: node 0 has it whole
		Layout lay = ring_layout(2, 2, 8, 2, 0);
		Settings set = settings_for_tests();
		set.assign_guard = false;
		FakeIo io;
		Node n(lay, default_link, set, 4, io, io);
		n.start(1 * S, 1, lay.stores[4]);
		CHECK(!n.membership().ready() && n.membership().shard() == 0);
		const uint64_t a = make_attempt(1, -1);
		const ValueName whole{ V_PARTIAL, 0, 1, 0 }, slice{ V_PARTIAL, 0, 1, 0, 1 };
		std::map<int, uint32_t> counter;
		uint64_t t = 2 * S;
		auto told = [&](int x, const std::vector<ValueName> &no) {	// x's record, and its "no" to a pull
			NodeRecord r;
			r.shard = lay.home(x);
			r.ready = true;
			r.version = 1u << 20;
			r.counter = ++counter[x];
			r.requests = { RequestStatus{ 1, a, 2, true } };
			Msg m = record_msg(r, x, no.empty() ? REC_PERIODIC : REC_NO);
			m.h.req_id = 1;
			m.data = record_data(r, no);
			n.message(t, std::move(m));
		};
		for (int x : { 0, 1, 5 })
			told(x, {});
		Msg p = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		p.h.attempt = a;
		p.h.src = 8;
		encode(p, PollMsg{ 1, -1, -1, -1, false, {} });
		n.message(t, std::move(p));
		CHECK(n.requests().count(1) == 1);
		const NodeRequest &c = n.requests().at(1);
		// each node pulled from answers at once: shard 1's are beyond the step; node 0 has what the mode says
		std::set<int> whole_of, slice_of;
		for (; t < 8 * S; t += n.tick_ns()) {
			io.out.clear();
			n.tick(t);
			for (size_t i = 0; i < io.out.size(); i++) {
				const int x = io.out[i].first;
				std::vector<PullItem> ws;
				if (io.out[i].second.h.type != K_PULL || !read_pull(io.out[i].second, ws) || (x != 0 && x != 1 && x != 5))
					continue;
				std::vector<ValueName> no;
				for (const PullItem &w : ws) {
					ValueName said = w.name;
					if (w.name == whole)
						whole_of.insert(x);
					if (w.name == slice)
						slice_of.insert(x);
					if ((w.name == whole || w.name == slice) && x != 0)
						said.kind |= NAME_BEYOND;
					else if ((mode == 1 && w.name == slice) || (mode == 2 && w.name == whole))
						said.kind |= NAME_HAVE;
					no.push_back(said);
				}
				told(x, no);
			}
			if (t % S < n.tick_ns())
				for (int x : { 0, 1, 5 })
					told(x, {});
		}
		CHECK(!n.membership().ready() && !c.state.held());
		CHECK(whole_of.count(1) && whole_of.count(5) && slice_of.count(1) && slice_of.count(5));	// both forms asked
		if (mode == 0)
			CHECK(c.wait.stuck() && !n.own_record().said_usable(c) && io.logged("a dead end at step 0"));
		else
			CHECK(!c.wait.stuck() && n.own_record().said_usable(c) && !io.logged("a dead end"));
		// with no state it takes what the first step from the start needs (Node::takes, by the step it works from)
		Msg v = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
		name_value(v.h, whole);
		v.h.attempt = a;
		v.h.src = 5;
		v.data = { 4 };
		n.message(++t, std::move(v));
		CHECK(c.values.has(whole) && !c.state.held());
		CHECK(!io.logged("WRONG"));
	}
}

// Follow the attempt: a value of an earlier attempt is not taken (the node that sent it drops its state when it hears
// of this attempt); one of this attempt is, and a greater attempt is taken: the node's values go with its state (each
// after the start is made again in the new attempt), but the tokens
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
	n.message(++t, request_msg(q, make_attempt(2, -1), 8));
	const NodeRequest &c = n.requests().at(1);
	n.partial_out(++t, n.membership().load_epoch(), 1, c.state.version(), 0, 0, { 3 });
	CHECK(c.computing.on() && c.computing.step() == 0 && c.computing.allreduce() == 0);
	auto partial = [&](uint64_t attempt) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
		name_value(m.h, ValueName{ V_PARTIAL, 0, 1, 0 });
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
	const ValueName sum0{ V_SUM, 0, 0, 0 };
	Msg tk = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);	// step 0's token, of this attempt
	name_value(tk.h, ValueName{ V_TOKEN, 0, 0, 0 });
	tk.h.attempt = make_attempt(2, -1);
	tk.h.aux2 = 1;
	tk.h.src = 5;
	tk.data.resize(4);
	const int32_t tok0 = 9;
	memcpy(tk.data.data(), &tok0, 4);
	n.message(++t, std::move(tk));
	CHECK(c.values.has(sum0) && c.values.token_of(0) == 9);
	partial(make_attempt(3, -1));		// a greater attempt: taken, step 0 computed again from the empty state
	CHECK(c.attempt == make_attempt(3, -1) && c.state.held() && c.state.done() == -1 && c.computing.on() && c.computing.step() == 0 && c.peers.top_told() == 5);
	CHECK(!c.values.has(sum0) && c.values.token_of(0) == 9);	// its values gone with the state, its tokens kept
	CHECK(!io.logged("WRONG"));
}

// A state dropped while the snapshot for a checkpoint was being taken (here: a new attempt): that checkpoint is not taken
// when the node comes to the step again once the common checkpoint is beyond it (Take and keep)
void test_checkpoint_of_dropped_state()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	set.checkpoint_every = 2;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// shard 0: stage 0
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;		// a prompt of one token (step 0); the client has the tokens of steps 0 .. 4
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	q.tokens = { 70, 71, 72, 73, 74 };
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
	const NodeRequest &c = n.requests().at(1);
	uint64_t t = 2 * S;
	auto done = [&](int32_t step) {
		StepResult d;
		d.hidden = { 1 };
		n.done(++t, n.membership().load_epoch(), 1, c.state.version(), step, std::move(d));
	};
	auto poll = [&](uint64_t attempt, int32_t common) {
		Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 8;
		encode(m, PollMsg{ 1, common, attempt_start(attempt), -1, false, {} });
		n.message(++t, std::move(m));
		n.tick(++t);
	};
	done(0);	// a checkpoint step: its snapshot, then the checkpoint
	CHECK(io.snapshots == 1 && c.state.saving() == 0);
	n.snapshot_ready(++t, n.membership().load_epoch(), 1, c.state.version(), c.state.n_past(), std::vector<char>(8, 0));
	CHECK(io.flash.count({ 1, 0, 0 }) && c.computing.on() && c.computing.step() == 1);
	done(1);
	done(2);	// the next checkpoint's snapshot is being taken ...
	CHECK(io.snapshots == 2 && c.state.snapshot_pending() && c.state.saving() == 2);
	poll(make_attempt(2, -1), -1);	// ... when another attempt, from the empty state, drops the state
	CHECK(c.attempt == make_attempt(2, -1) && !c.state.snapshot_pending() && c.computing.on() && c.computing.step() == 0);
	poll(make_attempt(2, -1), 4);	// the common checkpoint: step 4
	CHECK(c.common == 4 && io.flash.empty());
	done(0);
	done(1);
	done(2);	// older than the common checkpoint: no checkpoint
	CHECK(io.snapshots == 2 && !c.state.snapshot_pending() && c.computing.on() && c.computing.step() == 3);
	CHECK(!io.logged("WRONG"));
}

// A node starts with the checkpoints its storage holds; an attempt from a checkpoint's step starts from it,
// and the node tells its clients it has it
void test_start_with_checkpoints()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Snapshot sv;
	sv.M = 1;
	sv.last = 7;
	sv.n_past = 26;
	sv.blob = std::vector<char>(8, 6);
	io.flash[{ 1, 0, 6 }] = pack_snapshot(sv);
	Node n(lay, default_link, set, 4, io, io);
	n.start(1 * S, 2, lay.stores[4], { StoredCheckpoint{ 1, 0, 6, 1 * S } });
	CHECK(n.checkpoints().holds(1, 0, 6) && n.membership().incarnation() == 2 && n.membership().version() == (uint64_t)2 << 32);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
	m.h.attempt = make_attempt(3, 6);
	m.h.src = 8;
	encode(m, PollMsg{ 1, 6, 6, -1, false, {} });
	n.message(2 * S, std::move(m));
	const NodeRequest &c = n.requests().at(1);
	io.give_reads(n, 2 * S + 1);
	CHECK(c.state.held() && c.state.done() == 6 && c.state.n_past() == 26 && io.restores == 1);
	CHECK(io.logged("request 1: starts from its own checkpoint at step 6"));
	NodeRecord rec;
	std::vector<ValueName> names;
	bool said = false;
	for (const auto &[x, o] : io.out)
		if (x == 8 && o.h.type == K_RECORD && why_of(o) == REC_POLL && read_record(o, rec, names))
			said = rec.checkpoints == (std::vector<CheckpointEntry>{ { 1, 0, 6 } });
	CHECK(said);
	// a checkpoint read that comes when it is no longer the one to start from (here an attempt from the empty
	// state came meanwhile) is not taken
	auto poll = [&](uint64_t t, uint64_t attempt, int32_t common) {
		Msg p = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		p.h.attempt = attempt;
		p.h.src = 8;
		encode(p, PollMsg{ 1, common, attempt_start(attempt), -1, false, {} });
		n.message(t, std::move(p));
	};
	poll(3 * S, make_attempt(4, 6), 6);
	CHECK(!c.state.held() && io.reads.size() == 1);
	poll(3 * S + 1, make_attempt(5, -1), -1);
	CHECK(c.state.held() && c.state.done() == -1);
	io.give_reads(n, 3 * S + 2);
	CHECK(io.restores == 1 && c.state.held() && c.state.done() == -1 && n.checkpoints().reading().empty());
	// ... one that loses its state in the middle of an attempt takes its start again: the empty state, at once, not its
	// own checkpoint farther on (X(0, 6), the common checkpoint still, which it keeps, is read only to be pushed to its
	// storers); in an attempt from 6, its own checkpoint, its state said usable while it is read, as it will once started
	// from it
	NodeRequest &w = ProtocolTest::requests(n).at(1);
	w.peers.heard_top(6);			// the last stage is at step 6
	n.lost(4 * S, n.membership().load_epoch(), 1, w.state.version());
	n.tick(4 * S + 1);
	bool to_start = false;
	for (const auto &[k, r] : n.checkpoints().reading())
		to_start = to_start || r.start;
	CHECK(w.state.held() && w.state.done() == -1 && !to_start);
	poll(5 * S, make_attempt(6, 6), 6);
	CHECK(!w.state.held() && !fetching(n, w) && n.own_record().said_usable(w));
	n.tick(5 * S + 1);
	CHECK(io.reads.size() == 1 && n.own_record().said_usable(w));
	io.give_reads(n, 5 * S + 2);
	CHECK(w.state.held() && w.state.done() == 6 && io.restores == 2);
}
