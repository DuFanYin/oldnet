// Tests of a node's checkpoints (protocol/node/kv_cache/stored_checkpoints.h): which it keeps and tells, at which steps they are taken.
#include "tests/protocol/harness.h"

using namespace protocol;

// Checkpoints, a node (none written yet by its storage): it keeps the checkpoints it is sent, of any shard; tells them in
// answer to a poll; drops those older than the completed checkpoint it hears; starts an attempt from its own checkpoint of
// the start; pulls one it has not (its record says it can progress meanwhile); finds a lost value when every node there that can
// hold it says it has not
TEST(checkpoints_node)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	auto checkpoint = [&](uint64_t t, int from, int q, int32_t step, uint64_t attempt, uint32_t request_id = 1) {
		Snapshot sv;
		sv.M = 1;
		sv.last = 7;
		sv.n_past = 20 + step;
		sv.blob = std::vector<char>(8, (char)step);
		Msg m = make_msg(MsgKind::checkpoint, request_id, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = from;
		m.h.to = q;
		m.h.step = (uint32_t)step;
		m.data = pack_snapshot(sv);
		n.message(t, std::move(m));
	};
	auto poll = [&](uint64_t t, uint64_t attempt, int32_t common, uint32_t request_id = 1) {
		Msg m = make_msg(MsgKind::poll, request_id, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 8;
		encode(m, PollMsg{ 1, common, attempt_start(attempt), -1, false, false, false, PollData{} });
		io.forget_sent();
		n.message(t, std::move(m));
	};
	const uint64_t r1 = make_attempt(1, -1);
	checkpoint(2 * S, 1, 1, 2, r1);	// it stores shard 1
	checkpoint(2 * S, 2, 2, 2, r1);	// it does not store shard 2: kept all the same
	checkpoint(2 * S, 0, 0, 4, r1);
	checkpoint(2 * S, 0, 0, 3, r1, 2);	// another request's
	CHECK(n.checkpoints().has(1, 1, 2) && n.checkpoints().has(1, 0, 4) && n.checkpoints().has(1, 2, 2) && io.flash.size() == 4);
	poll(3 * S, r1, -1);	// a coordinator's poll is answered with the checkpoints of its request
	NodeRecord rec;
	std::vector<ValueName> names;
	CHECK(io.sent().size() == 1 && read_record(io.sent()[0].second, rec, names));
	CHECK(rec.checkpoints == (std::vector<CheckpointEntry>{ { 1, 0, 4, false }, { 1, 1, 2, false }, { 1, 2, 2, false } }) &&
	      rec.requests.size() == 2);
	poll(3 * S, r1, -1, 2);
	CHECK(io.sent().size() == 1 && read_record(io.sent()[0].second, rec, names));
	CHECK(rec.checkpoints == (std::vector<CheckpointEntry>{ { 2, 0, 3, false } }));
	poll(4 * S, r1, 4);		// the completed checkpoint: step 4
	CHECK(n.checkpoints().of(1)->size() == 1 && io.drops == 2 && n.requests().at(1).request.heard.completed_checkpoint.step() == 4);
	checkpoint(4 * S, 1, 1, 2, r1);	// older than the completed checkpoint: not kept
	CHECK(n.checkpoints().of(1)->size() == 1);
	// In flight: a checkpoint pulled is read from the storage once for the nodes that pull it meanwhile, sent to each
	// when read; while it is read nobody is told it is not here: each is told it is in flight (name_in_flight), as of a
	// value (it may not have heard of this node, which is not near it: it is not failed)
	const uint64_t given = n.counts().checkpoints_answered;
	auto pull_checkpoint = [&](uint64_t t, int from, int32_t step = 4, uint64_t attempt = make_attempt(1, -1)) {
		Msg m = make_msg(MsgKind::pull, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = from;
		set_heard(m.h, true);	// the asker hears this node
		m.data = ask_data({ ValueName{ v_checkpoint, 0, 0, step } });
		n.message(t, std::move(m));
	};
	auto sent = [&](int to) {
		int k = 0;
		for (const auto &[x, m] : io.sent())
			k += x == to && m.h.type == MsgKind::checkpoint && m.h.step == 4;
		return k;
	};
	auto in_flight = [&](int to) {	// its record, saying the checkpoint is in flight
		int k = 0;
		for (const auto &[x, m] : io.sent()) {
			NodeRecord r;
			std::vector<ValueName> v;
			k += x == to && m.h.type == MsgKind::record && why_of(m) == rec_no && read_record(m, r, v) && v.size() == 1 &&
			     v[0].kind == (v_checkpoint | name_in_flight);
		}
		return k;
	};
	io.forget_sent();
	pull_checkpoint(4 * S + 1, 5);
	CHECK(io.reads.size() == 1 && io.sent().size() == 1 && in_flight(5) == 1);
	pull_checkpoint(4 * S + 1, 5);
	pull_checkpoint(4 * S + 1, 6);
	CHECK(io.reads.size() == 1 && io.sent().size() == 3 && in_flight(5) == 2 && in_flight(6) == 1);
	// one pulled through another node (3 through 2) is sent it the same way, as an answer given at once is: where
	// the pull did not come, a connection may not work (the two cut from each other, both reaching the rest)
	{
		Msg m = make_msg(MsgKind::pull, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 3;
		m.data = ask_data({ ValueName{ v_checkpoint, 0, 0, 4 } });
		Msg w = make_msg(MsgKind::relay, 0, 0, 0, 0);
		w.h.src = 2;
		w.h.pos = 4;
		w.data = pack_inner(m);
		n.message(4 * S + 1, std::move(w));
	}
	CHECK(io.reads.size() == 1 && io.sent().size() == 4);
	io.forget_sent();
	io.wakes.clear();
	io.give_reads(n, 4 * S + ns_per_ms);	// sent when its link up is free, as it reckons (the answers before are off it)
	int through = 0;
	for (const auto &[x, m] : io.sent()) {
		Msg inner;
		through += x == 2 && m.h.type == MsgKind::relay && m.h.pos == 3 && unpack_inner(m.data, inner) && inner.h.type == MsgKind::checkpoint &&
			   inner.h.step == 4;
	}
	CHECK(io.sent().size() == 3 && sent(5) == 1 && sent(6) == 1 && sent(3) == 0 && through == 1 &&
	      n.counts().checkpoints_answered == given + 3 && n.checkpoints().reading().empty() && io.wakes.empty());	// none waits for the link
	// In flight: a checkpoint given is not read and sent again to the same node while it is in flight (until it has
	// left this node's link up, as it reckons), nor said not to be here; once it has, it is, as a value is
	io.forget_sent();
	pull_checkpoint(4 * S + ns_per_ms + 1, 5);
	CHECK(io.reads.empty() && io.sent().size() == 1 && in_flight(5) == 1);
	io.forget_sent();
	// its bytes still here (given lately): sent at once, not read, to both (the link takes a millisecond ahead: Uplink::
	// pace), each told it is in flight first (lane now, ahead of the pieces)
	pull_checkpoint(4 * S + 2 * ns_per_ms, 5);
	pull_checkpoint(4 * S + 2 * ns_per_ms, 7);
	io.settle();
	CHECK(io.reads.empty() && sent(5) == 1 && sent(7) == 1 && in_flight(5) == 1 && in_flight(7) == 1 && n.counts().checkpoints_answered == given + 5);
	for (int x : { 5, 7 }) {	// each its record first
		const auto &out = io.sent();
		auto first = [&](MsgKind k) {
			return std::find_if(out.begin(), out.end(), [&](const auto &y) { return y.first == x && y.second.h.type == k; }) - out.begin();
		};
		CHECK(first(MsgKind::record) < first(MsgKind::checkpoint));
	}
	// Their bytes go once ask_after_ms has gone by: read again. Its storage reads for its copies to the storage locations
	// too (woken, as its link up has room): the reads of the checkpoint asked for are counted, and what goes to the asker
	auto reads_of = [&](int32_t q, int32_t step) { return std::count(io.reads.begin(), io.reads.end(), std::make_tuple(1u, (int)q, step)); };
	const uint64_t later = 4 * S + 3 * ns_per_ms + ms_ns(set.ask_after_ms);
	n.tick(later);
	io.settle();
	io.forget_sent();
	pull_checkpoint(later, 6);
	io.settle();
	CHECK(reads_of(0, 4) == 1 && in_flight(6) == 1 && sent(6) == 0);
	io.give_reads(n, later + ns_per_ms);
	io.settle();
	CHECK(sent(6) == 1 && n.counts().checkpoints_answered == given + 6);
	// in attempt 1 its KV cache is the empty one: a KV cache is never given up for a checkpoint
	CHECK(n.requests().at(1).request.kv_cache().held() && n.requests().at(1).request.kv_cache().done() == -1 && io.restores == 0);
	// an attempt from step 4: its own checkpoint, read off the loop; able to progress meanwhile
	poll(5 * S, make_attempt(2, 4), 4);
	const RequestDelivery &d = n.requests().at(1);
	const NodeRequest &c = d.request;
	CHECK(!c.kv_cache().held() && node_can_progress(c, n.assignment().ready()) && reads_of(0, 4) == 1 && io.restores == 0);
	bool pulls_it = false;				// it has it: it does not pull it from the others
	for (uint64_t t = 5 * S + 1; t < 6 * S; t += n.tick_ns()) {
		n.tick(t);
		io.deliver([&](int, const Msg &m) {	// what leaves before the next tick
			pulls_it = pulls_it || (m.h.type == MsgKind::pull && pulled_names(m, names) && !names.empty() && names[0].kind == v_checkpoint);
		}, t + n.tick_ns() - 1);
	}
	CHECK(reads_of(0, 4) == 1 && !pulls_it);	// read once
	io.give_reads(n, 6 * S - 1);
	CHECK(c.kv_cache().held() && c.kv_cache().done() == 4 && c.kv_cache().n_past() == 24 && io.restores == 1);
	CHECK(c.heard.peers.last_stage_progress(c.attempt()) == 4 && io.logged("starts from its own checkpoint at step 4"));
	// an attempt from step 6, which it has not: it pulls it, and its record says it can progress meanwhile
	poll(6 * S, make_attempt(3, 6), 4);
	CHECK(!c.kv_cache().held() && fetching(n, c) && node_can_progress(c, n.assignment().ready()));
	std::map<int, std::vector<uint64_t>> pulled;	// when it pulled, of whom (its decisions come at their times: woken for them)
	for (uint64_t t = 6 * S; t < 7 * S; t += n.tick_ns()) {
		n.tick(t);
		io.deliver([&](int to, const Msg &m) {
			if (m.h.type == MsgKind::pull && pulled_names(m, names) && names == std::vector<ValueName>{ ValueName{ v_checkpoint, 0, 0, 6 } })
				pulled[to].push_back(io.now);
		}, t + n.tick_ns() - 1);
	}
	// of the givers (0, 3, 7: the nodes that store shard 0) those there, 3 and 7 (0 not heard for 4 s): the first by
	// ask_order alone after the wait (ask_after_ms), once more when its answer is overdue (missing_timeout_ms and a round
	// trip, twice trip_ms: none came from it before), and the next only when that one is overdue too (twice as long)
	const uint64_t q = ms_ns(set.missing_timeout_ms) + 2 * ms_ns(set.trip_ms), w0 = 6 * S + ms_ns(set.ask_after_ms);
	CHECK(pulled.size() == 2 && pulled[3].size() >= 2 && pulled[3][0] == w0 && pulled[3][1] >= w0 + q && pulled[3][1] < w0 + q + n.tick_ns() &&
	      pulled[7][0] >= pulled[3][1] + 2 * q && pulled[7][0] < pulled[3][1] + 2 * q + n.tick_ns());
	checkpoint(7 * S, 0, 0, 6, make_attempt(3, 6));
	CHECK(c.kv_cache().held() && c.kv_cache().done() == 6 && io.restores == 2 && n.checkpoints().has(1, 0, 6) && io.logged("starts from node 0's checkpoint at step 6"));
	// an attempt from step 8: node 0, the only one heard from, has not got it: a lost value
	poll(8 * S, make_attempt(4, 8), 4);
	CHECK(node_can_progress(c, n.assignment().ready()) && !c.kv_cache().held());
	Msg no = make_msg(MsgKind::record, 1, 0, 0, 0);
	no.h.flags = rec_no;
	no.h.src = 0;
	NodeRecord r0;
	r0.shard = 0;
	r0.ready = true;
	r0.version = 1u << 20;
	r0.counter = 1;
	r0.requests = { RequestStatus{ 1, make_attempt(4, 8), no_step, false } };
	bool dead = false;	// The attempt's start: the start is lost; its record says it cannot progress (Recompute)
	for (uint64_t t = 8 * S; t < 12 * S && !dead; t += n.tick_ns()) {
		n.tick(t);
		io.deliver([&](int to, const Msg &m) {	// node 0 answers each pull of it, as it comes
			if (to == 0 && m.h.type == MsgKind::pull && pulled_names(m, names) && names == std::vector<ValueName>{ ValueName{ v_checkpoint, 0, 0, 8 } }) {
				r0.counter++;
				no.data = record_data(r0, { ValueName{ v_checkpoint, 0, 0, 8 } });
				n.message(io.now, Msg(no));
			}
		}, t + n.tick_ns() - 1);
		dead = c.wait().lost();
	}
	CHECK(dead && !node_can_progress(c, n.assignment().ready()) && io.logged("a lost value at step 8"));
	// a checkpoint that cannot be read: forgotten, and nothing sent when that is found
	auto answers = [&](int x) {	// its answers to x's pulls: a checkpoint, or a record saying it has not or that it is in flight
		return std::count_if(io.sent().begin(), io.sent().end(), [&](const auto &y) {
			return y.first == x && (y.second.h.type == MsgKind::checkpoint || (y.second.h.type == MsgKind::record && why_of(y.second) == rec_no));
		});
	};
	io.flash.erase({ 1, 0, 6 });
	io.settle();
	io.forget_sent();
	pull_checkpoint(12 * S, 5, 6, make_attempt(4, 8));
	io.settle();
	CHECK(reads_of(0, 6) == 1 && answers(5) == 1 && in_flight(5) == 1);
	io.forget_sent();
	io.give_reads(n, 12 * S + 1);
	io.settle();
	CHECK(answers(5) == 0 && !n.checkpoints().has(1, 0, 6) && io.logged("its checkpoint of shard 0 at step 6 cannot be read"));
	// one read but not whole (cut off in its head): forgotten as one that cannot be read, here and in the storage. Node
	// 1's copy, kept and written, then cut off in the storage
	checkpoint(io.now + 1, 1, 0, 7, make_attempt(4, 8));
	n.checkpoint_written(io.now + 1, 1, 0, 7);
	CHECK(n.checkpoints().has(1, 0, 7) && io.flash.count({ 1, 0, 7 }));
	io.flash[{ 1, 0, 7 }] = std::vector<char>(8, 0);
	const int drops = io.drops;
	io.settle();
	io.forget_sent();
	pull_checkpoint(io.now + 1, 5, 7, make_attempt(4, 8));
	io.settle();
	CHECK(reads_of(0, 7) == 1 && answers(5) == 1 && in_flight(5) == 1);
	io.forget_sent();
	io.give_reads(n, io.now + 1);
	io.settle();
	CHECK(answers(5) == 0 && !n.checkpoints().has(1, 0, 7) && io.drops == drops + 1 && !io.flash.count({ 1, 0, 7 }) &&
	      io.logged("its checkpoint of shard 0 at step 7 cannot be read whole"));
	// A lost value waits for the answers to settle. An attempt from step 10: node 0's "no" comes long after the node
	// pulled from everyone (as after a cut); node 3, not heard of before, answers a moment later that the
	// checkpoint is in flight from it (name_in_flight): no lost value while it is alive. Heard no more, it has failed and
	// the lost value comes.
	poll(13 * S, make_attempt(5, 10), 4);
	CHECK(!c.kv_cache().held() && fetching(n, c) && node_can_progress(c, n.assignment().ready()) && !contacts_of(n).alive(3));
	const uint64_t t0 = 15 * S, half = ms_ns(set.ask_after_ms) / 2;
	uint64_t t = 13 * S;
	for (; t < t0 - ms_ns(set.ask_after_ms); t += n.tick_ns())
		n.tick(t);
	CHECK(d.asked.wide());		// it pulls from everyone, long before node 0's "no"
	for (; t < t0; t += n.tick_ns())
		n.tick(t);
	CHECK(!c.wait().lost() && !contacts_of(n).alive(0));
	r0.requests = { RequestStatus{ 1, make_attempt(5, 10), no_step, false } };
	auto no0 = [&](uint64_t t) {
		r0.counter++;
		no.data = record_data(r0, { ValueName{ v_checkpoint, 0, 0, 10 } });
		n.message(t, Msg(no));
	};
	no0(t0);
	bool early = false;
	for (uint64_t t = t0; t < t0 + half; t += n.tick_ns()) {
		n.tick(t);
		early = early || c.wait().lost();
	}
	CHECK(!early && contacts_of(n).alive(0) && node_can_progress(c, n.assignment().ready()));	// the answers have not settled
	NodeRecord r3 = r0;
	r3.shard = 3;
	Msg rec3 = make_msg(MsgKind::record, 1, 0, 0, 0);
	rec3.h.flags = rec_no;
	rec3.h.src = 3;
	for (uint64_t t = t0 + half; t < t0 + 3 * S; t += n.tick_ns()) {	// each pull answered by both
		no0(t);
		r3.counter++;
		rec3.data = record_data(r3, { ValueName{ (uint8_t)(v_checkpoint | name_in_flight), 0, 0, 10 } });
		n.message(t, Msg(rec3));
		n.tick(t);
		early = early || c.wait().lost();
	}
	CHECK(!early && contacts_of(n).alive(3) && node_can_progress(c, n.assignment().ready()));
	dead = false;
	for (uint64_t t = t0 + 3 * S; t < t0 + 3 * S + ms_ns(set.failure_timeout_ms) + 2 * S && !dead; t += n.tick_ns()) {
		no0(t);
		n.tick(t);
		dead = c.wait().lost();
	}
	CHECK(dead && !contacts_of(n).alive(3) && !node_can_progress(c, n.assignment().ready()));
}

// The completed checkpoint, a node's: the greatest a poll told, of any attempt (it belongs to none: it only rises). Its
// storage keeps the checkpoints of it and later, and the attempt's start (CheckpointRetention); the others go
TEST(completed_attempt)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	auto checkpoint = [&](uint64_t t, int q, int32_t step, uint64_t attempt) {
		Snapshot sv;
		sv.M = 1;
		sv.last = 7;
		sv.n_past = 20 + step;
		sv.blob = std::vector<char>(8, (char)step);
		Msg m = make_msg(MsgKind::checkpoint, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 1;
		m.h.to = q;
		m.h.step = (uint32_t)step;
		m.data = pack_snapshot(sv);
		n.message(t, std::move(m));
	};
	auto poll = [&](uint64_t t, uint64_t attempt, int32_t common) {
		Msg m = make_msg(MsgKind::poll, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 8;
		encode(m, PollMsg{ 1, common, attempt_start(attempt), -1, false, false, false, PollData{} });
		n.message(t, std::move(m));
	};
	auto has = [&](int32_t step) { return n.checkpoints().has(1, 1, step); };
	const uint64_t r1 = make_attempt(1, -1), r2 = make_attempt(2, 4);
	poll(2 * S, r1, -1);
	for (int32_t st : { 2, 4, 6 })
		checkpoint(2 * S + 1, 1, st, r1);
	CHECK(has(2) && has(4) && has(6));
	poll(3 * S, r1, 4);
	const NodeRequest &c = n.requests().at(1).request;
	CHECK(c.heard.completed_checkpoint.step() == 4 && !has(2) && has(4) && has(6));
	poll(4 * S, r2, 4);		// an attempt from 4
	CHECK(c.attempt() == r2 && c.heard.completed_checkpoint.step() == 4 && has(4) && has(6));
	poll(5 * S, r2, 6);		// the attempt's start stays
	CHECK(c.heard.completed_checkpoint.step() == 6 && has(4) && has(6));
	poll(6 * S, r1, 2);		// late, of attempt 1: nothing lower
	CHECK(c.heard.completed_checkpoint.step() == 6 && has(4) && has(6));
	poll(7 * S, make_attempt(3, -1), 6);	// an attempt from the empty KV cache: X(1, 4) is kept no more
	CHECK(c.heard.completed_checkpoint.step() == 6 && !has(4) && has(6));
	CHECK(!io.logged("WRONG"));
}

// The locations, Drop: a node keeps every checkpoint it is sent, of any shard, on its shard, storing it or not, and none
// goes when it leaves a shard; a coordinator's poll is answered with them
TEST(checkpoints_leave)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	auto checkpoint = [&](uint64_t t, int from, int q, int32_t step) {
		Snapshot sv;
		sv.M = 1;
		sv.last = 7;
		sv.n_past = 20 + step;
		sv.blob = std::vector<char>(8, (char)step);
		Msg m = make_msg(MsgKind::checkpoint, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = from;
		m.h.to = q;
		m.h.step = (uint32_t)step;
		m.data = pack_snapshot(sv);
		n.message(t, std::move(m));
	};
	auto has = [&](int q, int32_t step) { return n.checkpoints().has(1, q, step); };
	checkpoint(2 * S, 1, 1, 2);	// it stores shard 1
	checkpoint(2 * S, 0, 0, 4);	// its shard
	CHECK(has(1, 2) && has(0, 4) && io.flash.size() == 2);
	// to shard 2, which it does not store by the layout (node 0 stays on shard 0, farther on)
	n.message(3 * S, assign_msg(2, n.assignment().version(), 8, { NodeProgress{ 1, 0, make_attempt(1, -1), 7 } }));
	n.loaded(3 * S + 1, n.assignment().load_epoch(), true);
	CHECK(n.assignment().shard() == 2 && has(1, 2) && has(0, 4) && io.drops == 0);
	checkpoint(4 * S, 6, 2, 6);	// its shard's, now
	CHECK(has(2, 6) && io.flash.size() == 3);
	// to shard 3: off shard 2, which it does not store (node 2 stays on shard 2, farther on)
	n.message(5 * S, assign_msg(3, n.assignment().version(), 8, { NodeProgress{ 1, 2, make_attempt(1, -1), 7 } }));
	n.loaded(5 * S + 1, n.assignment().load_epoch(), true);
	CHECK(n.assignment().shard() == 3 && has(2, 6) && has(1, 2) && has(0, 4) && io.drops == 0 && io.flash.size() == 3);
	checkpoint(6 * S, 6, 2, 8);	// shard 2's: neither on it nor storing it
	CHECK(has(2, 8) && io.flash.size() == 4);
	// a coordinator's poll is answered with the checkpoints it keeps
	Msg pm = make_msg(MsgKind::poll, 1, 0, 0, 0);
	pm.h.attempt = make_attempt(1, -1);
	pm.h.src = 8;
	encode(pm, PollMsg{ 1, -1, -1, -1, false, false, false, PollData{} });
	io.forget_sent();
	n.message(7 * S, std::move(pm));
	NodeRecord rec;
	std::vector<ValueName> names;
	CHECK(io.sent().size() == 1 && read_record(io.sent()[0].second, rec, names));
	CHECK(rec.shard == 3 && rec.checkpoints == (std::vector<CheckpointEntry>{ { 1, 0, 4, false }, { 1, 1, 2, false }, { 1, 2, 6, false },
										  { 1, 2, 8, false } }));	// none written yet
	CHECK(!io.logged("WRONG"));
}

// A node gives at most checkpoints_given_most checkpoints at once, their bytes held: read or being read for the nodes
// that pull them, or for its copies, or given lately. Pulled one more, it reads none: the pull waits its turn, the taker
// told the checkpoint is in flight (name_in_flight) till about then; one of those it gives is given still. Once their
// bytes have gone (ask_after_ms after the last of them left), the one waiting is read, not pulled again. Shard 1's
// checkpoints, which node 4 stores and does not copy (not its shard's)
TEST(checkpoints_given_most)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	const uint64_t r1 = make_attempt(1, -1);
	for (int32_t step : { 2, 4, 6 }) {
		Snapshot sv;
		sv.M = 1;
		sv.last = 7;
		sv.n_past = 20 + step;
		sv.blob = std::vector<char>(8, (char)step);
		Msg m = make_msg(MsgKind::checkpoint, 1, 0, 0, 0);
		m.h.attempt = r1;
		m.h.src = 1;
		m.h.to = 1;
		m.h.step = (uint32_t)step;
		m.data = pack_snapshot(sv);
		n.message(2 * S, std::move(m));
	}
	CHECK(n.checkpoints().has(1, 1, 2) && n.checkpoints().has(1, 1, 4) && n.checkpoints().has(1, 1, 6));
	auto pull = [&](uint64_t t, int from, int32_t step) {
		Msg m = make_msg(MsgKind::pull, 1, 0, 0, 0);
		m.h.attempt = r1;
		m.h.src = from;
		set_heard(m.h, true);
		m.data = ask_data({ ValueName{ v_checkpoint, 0, 1, step } });
		n.message(t, std::move(m));
	};
	auto in_flight = [&](int to, int32_t step) {	// its record, saying the checkpoint is in flight
		int k = 0;
		for (const auto &[x, m] : io.sent()) {
			NodeRecord r;
			std::vector<ValueName> v;
			k += x == to && m.h.type == MsgKind::record && why_of(m) == rec_no && read_record(m, r, v) && v.size() == 1 &&
			     v[0].kind == (v_checkpoint | name_in_flight) && v[0].at == 1 && v[0].step == step;
		}
		return k;
	};
	static_assert(checkpoints_given_most == 2);
	io.forget_sent();
	pull(2 * S + 1, 5, 2);
	pull(2 * S + 1, 6, 4);
	CHECK(io.reads.size() == 2);
	pull(2 * S + 1, 7, 6);					// its turn waited for
	CHECK(io.reads.size() == 2 && in_flight(7, 6) == 1);
	pull(2 * S + 1, 7, 4);					// one it gives
	CHECK(io.reads.size() == 2 && in_flight(7, 4) == 1);
	io.give_reads(n, 2 * S + ns_per_ms);
	io.settle();
	CHECK(io.reads.empty());				// their bytes held, given lately
	const uint64_t later = 2 * S + ns_per_ms + ms_ns(set.ask_after_ms) + 50 * ns_per_ms;
	n.tick(later);
	CHECK(io.reads == (std::vector<std::tuple<uint32_t, int, int32_t>>{ { 1, 1, 6 } }));
}
