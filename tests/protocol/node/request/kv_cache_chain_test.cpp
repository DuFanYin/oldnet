// Tests of the KV cache chain (protocol/node/kv_cache/kv_cache_chain.h): where a node's KV cache starts from, following the attempt.
#include "tests/protocol/harness.h"

using namespace protocol;

// The attempt's start: where a node with no KV cache takes it from, the attempt's start (start_source): in an attempt from -1
// the empty KV cache, its own; else its shard's checkpoint of the start, its own if its storage holds it (written or not),
// else pulled from the locations, the directory's (on its shard, its storage locations) and those its coordinator told it, until every
// location there has said it has not (a lost value: its record says it cannot progress). Never another step's. A node with a
// KV cache takes nothing. Its record says which checkpoints its storage holds, and whether written.
TEST(checkpoint_sources)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);	// home shard 0
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	uint64_t t = 2 * S;
	auto poll = [&](uint64_t attempt, int32_t completed, int32_t last, const std::vector<int> &locations) {
		Msg m = make_msg(MsgKind::poll, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 8;
		encode(m, PollMsg{ 1, completed, attempt_start(attempt), last, false, false, false, PollData{ -1, 0, {}, {}, locations } });
		n.message(++t, std::move(m));
	};
	auto said = [&]() { return n.own_record().record(true, 1).requests.at(0); };
	auto held = [&]() { return n.own_record().record(true, 1).checkpoints; };
	poll(make_attempt(1, -1), -1, -1, {});
	const NodeRequest &c = n.requests().at(1).request;
	CHECK(c.kv_cache().held() && c.kv_cache().done() == -1);
	// the empty KV cache, in an attempt from -1: its own
	n.kv_cache_lost(++t, n.assignment().load_epoch(), 1, c.kv_cache().version());
	CHECK(start_source(n, c).step == -1 && start_source(n, c).own && said().can_progress);
	// node 0's copy of X(0, 6): its storage holds it, not written yet
	Msg x6 = make_msg(MsgKind::checkpoint, 1, 0, 0, 0);
	x6.h.attempt = make_attempt(1, -1);
	x6.h.src = 0;
	x6.h.to = 0;
	x6.h.step = 6;
	x6.data = { 1, 2 };
	n.message(++t, std::move(x6));
	CHECK(held() == (std::vector<CheckpointEntry>{ { 1, 0, 6, false } }));
	// an attempt from 4: the coordinator tells locations of X(0, 4), nodes 5 and 6; the last stage at 9. One of its own, of
	// another step: not taken
	poll(make_attempt(2, 4), 4, 9, { 5, 6 });
	CHECK(c.heard.peers.last_stage_progress(c.attempt()) == 9 && c.heard.start.told_location(5) && c.heard.start.told_location(6) && !c.heard.start.told_location(0));
	CHECK(start_source(n, c).step == 4 && !start_source(n, c).own && fetching(n, c) && said().can_progress);
	const std::vector<int> h4 = c.heard.start.locations(ValueName{ v_checkpoint, 0, 0, 4 }, n.assignment().context(), 4);
	CHECK(std::count(h4.begin(), h4.end(), 5) == 1 && std::count(h4.begin(), h4.end(), 6) == 1);
	// every location there says it has not: a lost value, and it cannot progress
	const ValueName x4{ v_checkpoint, 0, 0, 4 };
	uint32_t counter = 0;
	for (uint64_t u = t + 1; u < t + 8 * S && !c.wait().lost(); u += n.tick_ns()) {
		io.forget_sent();
		n.tick(u);
		for (const auto &[x, m] : io.sent()) {
			std::vector<ValueName> names;
			if (m.h.type != MsgKind::pull || !pulled_names(m, names) || std::count(names.begin(), names.end(), x4) == 0)
				continue;
			NodeRecord r;
			r.shard = layout.home(x);
			r.ready = true;
			r.version = 1u << 20;
			r.counter = ++counter;
			r.requests = { RequestStatus{ 1, make_attempt(2, 4), no_step, false } };
			Msg no = record_msg(r, x, rec_no, 1);
			no.h.attempt = make_attempt(2, 4);
			no.data = record_data(r, { x4 });
			n.message(u, std::move(no));
		}
		if (u % S < n.tick_ns())	// its coordinator polls every period
			n.message(u, poll_msg(1, make_attempt(2, 4), 4, 9, { 5, 6 }));
		t = u;
	}
	CHECK(c.wait().lost() && fetching(n, c) && !said().can_progress);
	// an attempt from 6: its own checkpoint of the start, taken, written or not, and said written once written
	poll(make_attempt(3, 6), 6, -1, {});
	CHECK(start_source(n, c).step == 6 && start_source(n, c).own && !fetching(n, c) && said().can_progress);
	n.checkpoint_written(++t, 1, 0, 6);
	CHECK(held() == (std::vector<CheckpointEntry>{ { 1, 0, 6, true } }));
	CHECK(start_source(n, c).step == 6 && start_source(n, c).own && !fetching(n, c) && said().can_progress);
	// a KV cache, able to progress or not: nothing to take. Here the checkpoint read, its KV cache
	Snapshot sv{ 1, 7, 7, { 9 } };
	io.flash[{ 1, 0, 6 }] = pack_snapshot(sv);
	n.tick(++t);
	io.give_reads(n, ++t);
	CHECK(c.kv_cache().held() && c.kv_cache().done() == 6 && start_source(n, c).step == no_step && !fetching(n, c));
	// a new attempt: the list goes, and the last stage's step is the start
	poll(make_attempt(4, 6), 6, -1, {});
	CHECK(!c.heard.start.told_location(5) && !c.heard.start.told_location(6) && c.heard.peers.last_stage_progress(c.attempt()) == 6);
	CHECK(!io.logged("WRONG"));
}

// A suspect location, The start: shard 3's checkpoints are on node 3 alone, which answers until 1.5 s (asked at 2 s), when
// the completed checkpoint is 8. Shard 2's nodes cannot progress from 4.5 s: the start would be step 8 with node 3 there and
// the empty KV cache without it, so the recomputation waits for node 3, failed at 7 s, and starts from the empty KV cache
// (not from step 8 at 5 s, which nobody but node 3 holds).
TEST(missing_source)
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
	CHECK(s.net.poll.completed_checkpoint == 8);
	who.erase(3);
	for (int t = 3; t <= 4; t++)
		s.period(t * S, with_checkpoints(who));
	who[2] = s.rec(2, false, make_attempt(1, -1), 10);
	who[6] = s.rec(6, false, make_attempt(1, -1), 10);
	s.period(5 * S, with_checkpoints(who));
	CHECK(s.c.counts().recomputations.empty() && s.net.poll.completed_checkpoint == 8);
	s.period(6 * S, with_checkpoints(who));
	CHECK(s.c.counts().recomputations.empty());
	s.period(7 * S, with_checkpoints(who));
	CHECK(s.c.counts().recomputations.size() == 1 && s.c.attempt() == make_attempt(2, -1));
}

// What the first step from the attempt's start needs, asked of while the shard loads (Computing::first_step_missing;
// the integrated model's NodeCanProgress of a node with no KV cache): node 4 loads shard 0 (stage 0, rank 0) in an
// attempt from the empty KV cache, the request in hand; shard 1's nodes (1, 5) are beyond step 0 and keep none of it.
// Node 4 asks of shard 1's partial sum of step 0's first all-reduce in the one form that all-reduce goes in, as the
// compute side's sizes and the step's tokens tell every node (whole; in slices, its slice of rank 0), never in the
// other. Nobody holding it, a lost value: its record says it cannot progress before its shard is loaded (and its
// coordinator recomputes). Node 0 (shard 0) holding it: no lost value.
TEST(first_step_while_loading)
{
	for (int mode = 0; mode < 4; mode++) {	// whole or in slices (mode & 1); nobody holds it, or node 0 does (mode & 2)
		const bool sliced = mode & 1, held = mode & 2;
		Layout layout = ring_layout(2, 2, 8, 2);
		Settings set = settings_for_tests();
		if (sliced)
			set.slices_save_ms = -1000;	// in slices whatever they save
		FakeIo io;
		io.allreduce_sizes = { { 0, 32 } };
		TestNode n(layout, default_link, set, 4, io);
		n.start(1 * S, 1, layout.stores[4]);
		CHECK(!n.assignment().ready() && n.assignment().shard() == 0);
		const uint64_t a = make_attempt(1, -1);
		const ValueName whole{ v_partial, 0, 1, 0 }, slice{ v_partial, 0, 1, 0, 1 };
		const ValueName form = sliced ? slice : whole, other = sliced ? whole : slice;
		std::map<int, uint32_t> counter;
		uint64_t t = 2 * S;
		auto told = [&](int x, const std::vector<ValueName> &no) {	// x's record, and its "no" to a pull
			NodeRecord r;
			r.shard = layout.home(x);
			r.ready = true;
			r.version = 1u << 20;
			r.counter = ++counter[x];
			r.requests = { RequestStatus{ 1, a, 2, true } };
			Msg m = record_msg(r, x, no.empty() ? rec_told : rec_no);
			m.h.request_id = 1;
			m.data = record_data(r, no);
			n.message(std::max(t, io.now), std::move(m));	// as it comes: the device's time, once what it answers has left
		};
		auto poll = [&] {	// the coordinator's, on node 8: it is there
			Msg p = make_msg(MsgKind::poll, 1, 0, 0, 0);
			p.h.attempt = a;
			p.h.src = 8;
			encode(p, PollMsg{ 1, -1, -1, -1, false, false, false, PollData{} });
			n.message(std::max(t, io.now), std::move(p));
		};
		for (int x : { 0, 1, 5 })
			told(x, {});
		poll();
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		n.message(t, request_msg(q, a, 8));
		CHECK(n.requests().count(1) == 1 && n.requests().at(1).request.shape().has_request());
		const NodeRequest &c = n.requests().at(1).request;
		// each node pulled from answers at once: shard 1's are beyond the step; node 0 has it if the mode says so
		std::set<int> form_of, other_of;
		for (; t < 8 * S; t += n.tick_ns()) {
			n.tick(t);
			io.deliver([&](int x, const Msg &sent) {
				std::vector<PullItem> ws;
				if (sent.h.type != MsgKind::pull || !read_pull(sent, ws) || (x != 0 && x != 1 && x != 5))
					return;
				std::vector<ValueName> no;
				for (const PullItem &w : ws) {
					ValueName said = w.name;
					if (w.name == form)
						form_of.insert(x);
					if (w.name == other)
						other_of.insert(x);
					if (w.name == form && x != 0)
						said.kind |= name_beyond;
					else if (held && w.name == form)
						said.kind |= name_have;
					no.push_back(said);
				}
				told(x, no);
			}, t + n.tick_ns() - 1);	// what leaves before the next tick
			if (t % S < n.tick_ns()) {
				for (int x : { 0, 1, 5 })
					told(x, {});
				poll();
			}
		}
		CHECK(!n.assignment().ready() && !c.kv_cache().held());
		CHECK(form_of.count(1) && form_of.count(5) && other_of.empty());	// the one form asked
		if (!held)
			CHECK(c.wait().lost() && !node_can_progress(c, n.assignment().ready()) && io.logged("a lost value at step 0"));
		else
			CHECK(!c.wait().lost() && node_can_progress(c, n.assignment().ready()) && !io.logged("a lost value"));
		// with no KV cache it takes what the first step from the start needs (Computing::takes, by the step it works from)
		Msg v = make_msg(MsgKind::value, 1, 0, 0, 1);
		name_value(v.h, form);
		v.h.attempt = a;
		v.h.src = 5;
		v.data = { 4 };
		n.message(++t, std::move(v));
		CHECK(c.values().has(form) && !c.kv_cache().held());
		CHECK(!io.logged("WRONG"));
	}
}

// Follow the attempt: a value of an earlier attempt is not taken (the node that sent it drops its KV cache when it hears
// of this attempt); one of this attempt is, and a greater attempt is taken: the node's values go with its KV cache (each
// after the start is made again in the new attempt), but the tokens
TEST(old_attempt_values)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);	// shard 0: stage 0, with shard 1
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	uint64_t t = 2 * S;
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(++t, request_msg(q, make_attempt(2, -1), 8));
	const NodeRequest &c = n.requests().at(1).request;
	n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3 });
	CHECK(c.computing().on() && c.computing().step() == 0 && c.computing().allreduce() == 0);
	auto partial = [&](uint64_t attempt) {
		Msg m = make_msg(MsgKind::value, 1, 0, 0, 1);
		name_value(m.h, ValueName{ v_partial, 0, 1, 0 });
		m.h.attempt = attempt;
		m.h.aux2 = 6;	// the last stage has done step 5, says the sender
		m.h.src = 5;
		m.data = { 4 };
		n.message(++t, std::move(m));
	};
	partial(make_attempt(1, -1));
	CHECK(io.sums.empty() && c.computing().allreduce() == 0 && c.heard.peers.last_stage_progress(c.attempt()) == -1 && c.attempt() == make_attempt(2, -1));
	partial(make_attempt(2, -1));
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 1 && io.sums[0][0] == 7 && c.computing().allreduce() == -1 && c.heard.peers.last_stage_progress(c.attempt()) == 5);
	const ValueName sum0{ v_sum, 0, 0, 0 };
	Msg tk = make_msg(MsgKind::value, 1, 0, 0, 1);	// step 0's token, of this attempt
	name_value(tk.h, ValueName{ v_token, 0, 0, 0 });
	tk.h.attempt = make_attempt(2, -1);
	tk.h.aux2 = 1;
	tk.h.src = 5;
	tk.data.resize(4);
	const int32_t tok0 = 9;
	memcpy(tk.data.data(), &tok0, 4);
	n.message(++t, std::move(tk));
	CHECK(c.values().has(sum0) && c.values().token_of(0) == 9);
	partial(make_attempt(3, -1));		// a greater attempt: taken, step 0 computed again from the empty KV cache
	CHECK(c.attempt() == make_attempt(3, -1) && c.kv_cache().held() && c.kv_cache().done() == -1 && c.computing().on() && c.computing().step() == 0 && c.heard.peers.last_stage_progress(c.attempt()) == 5);
	CHECK(!c.values().has(sum0) && c.values().token_of(0) == 9);	// its values gone with the KV cache, its tokens kept
	CHECK(!io.logged("WRONG"));
}

// A KV cache dropped while the snapshot for a checkpoint was being taken (here: a new attempt): that checkpoint is not taken
// when the node comes to the step again once the completed checkpoint is beyond it (Where)
TEST(checkpoint_of_dropped_kv_cache)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);	// shard 0: stage 0
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Request q;		// a prompt of one token (step 0); the coordinator has the tokens of steps 0 .. 4
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	q.tokens = { 70, 71, 72, 73, 74 };
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
	const NodeRequest &c = n.requests().at(1).request;
	uint64_t t = 2 * S;
	auto done = [&](int32_t step) { step_done(n, ++t, 1, c.kv_cache().version(), step); };
	auto poll = [&](uint64_t attempt, int32_t completed) {
		Msg m = make_msg(MsgKind::poll, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 8;
		encode(m, PollMsg{ 1, completed, attempt_start(attempt), -1, false, false, false, PollData{} });
		n.message(++t, std::move(m));
		n.tick(++t);
	};
	done(0);	// a checkpoint step: its snapshot, then the checkpoint
	CHECK(io.snapshots == 1 && c.kv_cache().checkpoint_snapshot_step() == 0);
	n.snapshot_ready(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), c.kv_cache().n_past(), std::vector<char>(8, 0));
	CHECK(io.flash.count({ 1, 0, 0 }) && c.computing().on() && c.computing().step() == 1);
	done(1);
	done(2);	// the next checkpoint's snapshot is being taken ...
	CHECK(io.snapshots == 2 && c.kv_cache().snapshot_pending() && c.kv_cache().checkpoint_snapshot_step() == 2);
	poll(make_attempt(2, -1), -1);	// ... when another attempt, from the empty KV cache, drops the KV cache
	CHECK(c.attempt() == make_attempt(2, -1) && !c.kv_cache().snapshot_pending() && c.computing().on() && c.computing().step() == 0);
	poll(make_attempt(2, -1), 4);	// the completed checkpoint: step 4
	CHECK(c.heard.completed_checkpoint.step() == 4 && io.flash.empty());
	done(0);
	done(1);
	done(2);	// older than the completed checkpoint: no checkpoint
	CHECK(io.snapshots == 2 && !c.kv_cache().snapshot_pending() && c.computing().on() && c.computing().step() == 3);
	CHECK(!io.logged("WRONG"));
}

// A node starts with the checkpoints its storage holds; an attempt from a checkpoint's step starts from it,
// and the node tells its coordinators it has it
TEST(start_with_checkpoints)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	Snapshot sv;
	sv.M = 1;
	sv.last = 7;
	sv.n_past = 26;
	sv.blob = std::vector<char>(8, 6);
	io.flash[{ 1, 0, 6 }] = pack_snapshot(sv);
	TestNode n(layout, default_link, set, 4, io);
	n.start(1 * S, 2, layout.stores[4], { StoredCheckpoint{ 1, 0, 6, 1 * S } });
	CHECK(n.checkpoints().has(1, 0, 6) && (n.assignment().version() >> 32) == 2 && n.assignment().version() == (uint64_t)2 << 32);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Msg m = make_msg(MsgKind::poll, 1, 0, 0, 0);
	m.h.attempt = make_attempt(3, 6);
	m.h.src = 8;
	encode(m, PollMsg{ 1, 6, 6, -1, false, false, false, PollData{} });
	n.message(2 * S, std::move(m));
	const NodeRequest &c = n.requests().at(1).request;
	io.give_reads(n, 2 * S + 1);
	CHECK(c.kv_cache().held() && c.kv_cache().done() == 6 && c.kv_cache().n_past() == 26 && io.restores == 1);
	CHECK(io.logged("request 1: starts from its own checkpoint at step 6"));
	NodeRecord rec;
	std::vector<ValueName> names;
	bool said = false;
	for (const auto &[x, o] : io.sent())
		if (x == 8 && o.h.type == MsgKind::record && why_of(o) == rec_poll && read_record(o, rec, names))
			said = rec.checkpoints == (std::vector<CheckpointEntry>{ { 1, 0, 6 } });
	CHECK(said);
	// a checkpoint read that comes when it is no longer the one to start from (here an attempt from the empty
	// KV cache came meanwhile) is not taken
	auto poll = [&](uint64_t t, uint64_t attempt, int32_t completed) {
		Msg p = make_msg(MsgKind::poll, 1, 0, 0, 0);
		p.h.attempt = attempt;
		p.h.src = 8;
		encode(p, PollMsg{ 1, completed, attempt_start(attempt), -1, false, false, false, PollData{} });
		n.message(t, std::move(p));
	};
	poll(3 * S, make_attempt(4, 6), 6);
	CHECK(!c.kv_cache().held() && io.reads.size() == 1);
	poll(3 * S + 1, make_attempt(5, -1), -1);
	CHECK(c.kv_cache().held() && c.kv_cache().done() == -1);
	io.give_reads(n, 3 * S + 2);
	CHECK(io.restores == 1 && c.kv_cache().held() && c.kv_cache().done() == -1 && n.checkpoints().reading().empty());
	// ... one that loses its KV cache in the middle of an attempt takes its start again: the empty KV cache, at once, not its
	// own checkpoint farther on (X(0, 6), the completed checkpoint still, which it keeps, is read only to be pushed to its
	// storage locations); in an attempt from 6, its own checkpoint, its KV cache said it can progress while it is read, as it will once started
	// from it
	const NodeRequest &w = n.requests().at(1).request;
	n.message(4 * S - 1, poll_msg(1, make_attempt(5, -1), -1, 6));	// the last stage is at step 6
	n.kv_cache_lost(4 * S, n.assignment().load_epoch(), 1, w.kv_cache().version());
	n.tick(4 * S + 1);
	bool to_start = false;
	for (const auto &[k, r] : n.checkpoints().reading())
		to_start = to_start || r.start;
	CHECK(w.kv_cache().held() && w.kv_cache().done() == -1 && !to_start);
	poll(5 * S, make_attempt(6, 6), 6);
	CHECK(!w.kv_cache().held() && !fetching(n, w) && node_can_progress(w, n.assignment().ready()));
	n.tick(5 * S + 1);
	CHECK(io.reads.size() == 1 && io.reads_to_start.count(io.reads[0]) && node_can_progress(w, n.assignment().ready()));
	io.give_reads(n, 5 * S + 2);
	CHECK(w.kv_cache().held() && w.kv_cache().done() == 6 && io.restores == 2);
}
