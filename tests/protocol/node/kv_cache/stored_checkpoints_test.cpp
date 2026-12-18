// Tests of a node's checkpoints (protocol/node/kv_cache/stored_checkpoints.h): which it keeps and tells, at which steps they are taken.
#include "tests/protocol/harness.h"

using namespace protocol;

// Checkpoints, a node (none written yet by its storage): it keeps the checkpoints it is sent, of any shard; tells them in
// answer to a poll; drops those older than the completed checkpoint it hears; starts an attempt from its own checkpoint of
// the start; pulls one it has not (its record says it can progress meanwhile); finds a lost value when every node there that can
// hold it says it has not
TEST(checkpoints_node)
{
	Layout layout = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	set.pushing_nodes = 0;	// none of its checkpoints pushed (Where): what it sends here is what it is asked
	FakeIo io;
	Node n(layout, default_link, set, 4, io, io, io, io);	// home shard 0; it stores shards 0 and 1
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
		encode(m, PollMsg{ 1, common, attempt_start(attempt), -1, false, {} });
		io.out.clear();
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
	CHECK(io.out.size() == 1 && read_record(io.out[0].second, rec, names));
	CHECK(rec.checkpoints == (std::vector<CheckpointEntry>{ { 1, 0, 4, false }, { 1, 1, 2, false }, { 1, 2, 2, false } }) &&
	      rec.requests.size() == 2);
	poll(3 * S, r1, -1, 2);
	CHECK(io.out.size() == 1 && read_record(io.out[0].second, rec, names));
	CHECK(rec.checkpoints == (std::vector<CheckpointEntry>{ { 2, 0, 3, false } }));
	poll(4 * S, r1, 4);		// the completed checkpoint: step 4
	CHECK(n.checkpoints().of(1)->size() == 1 && io.drops == 2 && n.requests().at(1).completed_checkpoint == 4);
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
		for (const auto &[x, m] : io.out)
			k += x == to && m.h.type == MsgKind::checkpoint && m.h.step == 4;
		return k;
	};
	auto in_flight = [&](int to) {	// its record, saying the checkpoint is in flight
		int k = 0;
		for (const auto &[x, m] : io.out) {
			NodeRecord r;
			std::vector<ValueName> v;
			k += x == to && m.h.type == MsgKind::record && why_of(m) == rec_no && read_record(m, r, v) && v.size() == 1 &&
			     v[0].kind == (v_checkpoint | name_in_flight);
		}
		return k;
	};
	io.out.clear();
	pull_checkpoint(4 * S + 1, 5);
	CHECK(io.reads.size() == 1 && io.out.size() == 1 && in_flight(5) == 1);
	pull_checkpoint(4 * S + 1, 5);
	pull_checkpoint(4 * S + 1, 6);
	CHECK(io.reads.size() == 1 && io.out.size() == 3 && in_flight(5) == 2 && in_flight(6) == 1);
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
	CHECK(io.reads.size() == 1 && io.out.size() == 4);
	io.out.clear();
	io.wakes.clear();
	io.give_reads(n, 4 * S + ns_per_ms);	// sent when its link up is free, as it reckons (the answers before are off it)
	int through = 0;
	for (const auto &[x, m] : io.out) {
		Msg inner;
		through += x == 2 && m.h.type == MsgKind::relay && m.h.pos == 3 && unpack_inner(m.data, inner) && inner.h.type == MsgKind::checkpoint &&
			   inner.h.step == 4;
	}
	CHECK(io.out.size() == 3 && sent(5) == 1 && sent(6) == 1 && sent(3) == 0 && through == 1 &&
	      n.counts().checkpoints_answered == given + 3 && n.checkpoints().reading().empty() && io.wakes.empty());	// none waits for the link
	// In flight: a checkpoint given is not read and sent again to the same node while it is in flight (until it has
	// left this node's link up, as it reckons), nor said not to be here; once it has, it is, as a value is
	io.out.clear();
	pull_checkpoint(4 * S + ns_per_ms + 1, 5);
	CHECK(io.reads.empty() && io.out.size() == 1 && in_flight(5) == 1);
	io.out.clear();
	// its bytes still here (given lately): sent at once, not read; the second when the first has left its link up
	pull_checkpoint(4 * S + 2 * ns_per_ms, 5);
	pull_checkpoint(4 * S + 2 * ns_per_ms, 7);
	CHECK(io.reads.empty() && sent(5) == 1 && sent(7) == 0 && in_flight(5) == 1 && in_flight(7) == 1 &&
	      !io.wakes.empty() && io.wakes.back() > 4 * S + 2 * ns_per_ms && n.counts().checkpoints_answered == given + 5);
	for (int i = 0; i < 3 && sent(7) == 0; i++)	// the records said meanwhile go ahead of it: woken again
		n.woken(io.wakes.back());
	CHECK(sent(7) == 1);
	n.tick(4 * S + 3 * ns_per_ms + ms_ns(set.ask_after_ms));	// their bytes go once ask_after_ms has gone by: read again
	io.out.clear();
	pull_checkpoint(4 * S + 3 * ns_per_ms + ms_ns(set.ask_after_ms), 6);
	CHECK(io.reads.size() == 1 && in_flight(6) == 1 && sent(6) == 0);
	io.give_reads(n, 4 * S + 4 * ns_per_ms + ms_ns(set.ask_after_ms));
	CHECK(sent(6) == 1 && n.counts().checkpoints_answered == given + 6);
	// in attempt 1 its KV cache is the empty one: a KV cache is never given up for a checkpoint
	CHECK(n.requests().at(1).kv_cache.held() && n.requests().at(1).kv_cache.done() == -1 && io.restores == 0);
	// an attempt from step 4: its own checkpoint, read off the loop; able to progress meanwhile
	poll(5 * S, make_attempt(2, 4), 4);
	const NodeRequest &c = n.requests().at(1);
	CHECK(!c.kv_cache.held() && n.own_record().node_can_progress(c) && io.reads.size() == 1 && io.restores == 0);
	bool pulls_it = false;				// it has it: it does not pull it from the others
	for (uint64_t t = 5 * S + 1; t < 6 * S; t += n.tick_ns()) {
		io.out.clear();
		n.tick(t);
		for (const auto &[to, m] : io.out)
			pulls_it = pulls_it || (m.h.type == MsgKind::pull && pulled_names(m, names) && !names.empty() && names[0].kind == v_checkpoint);
	}
	CHECK(io.reads.size() == 1 && !pulls_it);	// read once
	io.give_reads(n, 6 * S - 1);
	CHECK(c.kv_cache.held() && c.kv_cache.done() == 4 && c.kv_cache.n_past() == 24 && io.restores == 1);
	CHECK(c.peers.last_stage_progress(c.attempt) == 4 && io.logged("starts from its own checkpoint at step 4"));
	// an attempt from step 6, which it has not: it pulls it, and its record says it can progress meanwhile
	poll(6 * S, make_attempt(3, 6), 4);
	CHECK(!c.kv_cache.held() && fetching(n, c) && n.own_record().node_can_progress(c));
	std::map<int, std::vector<uint64_t>> pulled;
	for (uint64_t t = 6 * S; t < 7 * S; t += n.tick_ns()) {
		io.out.clear();
		n.tick(t);
		for (const auto &[to, m] : io.out)
			if (m.h.type == MsgKind::pull && pulled_names(m, names) && names == std::vector<ValueName>{ ValueName{ v_checkpoint, 0, 0, 6 } })
				pulled[to].push_back(t);
	}
	// of the givers (0, 3, 7: the nodes that store shard 0) those there, 3 and 7 (0 not heard for 4 s): the first by
	// ask_order alone after the wait (ask_after_ms), once more when its answer is overdue (missing_timeout_ms: none came from it
	// before), and the next only when that one is overdue too (twice as long)
	const uint64_t q = ms_ns(set.missing_timeout_ms), w0 = 6 * S + ms_ns(set.ask_after_ms);
	CHECK(pulled.size() == 2 && pulled[3].size() >= 2 && pulled[3][0] == w0 && pulled[3][1] >= w0 + q && pulled[3][1] < w0 + q + n.tick_ns() &&
	      pulled[7][0] >= pulled[3][1] + 2 * q && pulled[7][0] < pulled[3][1] + 2 * q + n.tick_ns());
	checkpoint(7 * S, 0, 0, 6, make_attempt(3, 6));
	CHECK(c.kv_cache.held() && c.kv_cache.done() == 6 && io.restores == 2 && n.checkpoints().has(1, 0, 6) && io.logged("starts from node 0's checkpoint at step 6"));
	// an attempt from step 8: node 0, the only one heard from, has not got it: a lost value
	poll(8 * S, make_attempt(4, 8), 4);
	CHECK(n.own_record().node_can_progress(c) && !c.kv_cache.held());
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
		io.out.clear();
		n.tick(t);
		for (const auto &[to, m] : io.out)	// node 0 answers each pull of it
			if (to == 0 && m.h.type == MsgKind::pull && pulled_names(m, names) && names == std::vector<ValueName>{ ValueName{ v_checkpoint, 0, 0, 8 } }) {
				r0.counter++;
				no.data = record_data(r0, { ValueName{ v_checkpoint, 0, 0, 8 } });
				n.message(t, Msg(no));
			}
		dead = c.wait.lost();
	}
	CHECK(dead && !n.own_record().node_can_progress(c) && io.logged("a lost value at step 8"));
	// a checkpoint that cannot be read: forgotten, and nothing sent when that is found
	io.flash.erase({ 1, 0, 6 });
	io.out.clear();
	pull_checkpoint(12 * S, 5, 6, make_attempt(4, 8));
	CHECK(io.reads.size() == 1 && io.out.size() == 1 && in_flight(5) == 1);
	io.out.clear();
	io.give_reads(n, 12 * S + 1);
	CHECK(io.out.empty() && !n.checkpoints().has(1, 0, 6) && io.logged("its checkpoint of shard 0 at step 6 cannot be read"));
	// one read but not whole (cut off in its head): forgotten as one that cannot be read, here and in the storage. Node
	// 1's copy, kept and written, then cut off in the storage
	checkpoint(12 * S, 1, 0, 7, make_attempt(4, 8));
	n.checkpoint_written(12 * S + 1, 1, 0, 7);
	CHECK(n.checkpoints().has(1, 0, 7) && io.flash.count({ 1, 0, 7 }));
	io.flash[{ 1, 0, 7 }] = std::vector<char>(8, 0);
	const int drops = io.drops;
	io.out.clear();
	pull_checkpoint(12 * S + 2, 5, 7, make_attempt(4, 8));
	CHECK(io.reads.size() == 1 && io.out.size() == 1 && in_flight(5) == 1);
	io.out.clear();
	io.give_reads(n, 12 * S + 3);
	CHECK(io.out.empty() && !n.checkpoints().has(1, 0, 7) && io.drops == drops + 1 && !io.flash.count({ 1, 0, 7 }) &&
	      io.logged("its checkpoint of shard 0 at step 7 cannot be read whole"));
	// A lost value waits for the answers to settle. An attempt from step 10: node 0's "no" comes long after the node
	// pulled from everyone (as after a cut); node 3, not heard of before, answers a moment later that the
	// checkpoint is in flight from it (name_in_flight): no lost value while it is alive. Heard no more, it has failed and
	// the lost value comes.
	poll(13 * S, make_attempt(5, 10), 4);
	CHECK(!c.kv_cache.held() && fetching(n, c) && n.own_record().node_can_progress(c) && !contacts_of(n).alive(3, n.clock().now()));
	const uint64_t t0 = 15 * S, half = ms_ns(set.ask_after_ms) / 2;
	uint64_t t = 13 * S;
	for (; t < t0 - ms_ns(set.ask_after_ms); t += n.tick_ns())
		n.tick(t);
	CHECK(c.asked.wide());		// it pulls from everyone, long before node 0's "no"
	for (; t < t0; t += n.tick_ns())
		n.tick(t);
	CHECK(!c.wait.lost() && !contacts_of(n).alive(0, n.clock().now()));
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
		early = early || c.wait.lost();
	}
	CHECK(!early && contacts_of(n).alive(0, n.clock().now()) && n.own_record().node_can_progress(c));	// the answers have not settled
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
		early = early || c.wait.lost();
	}
	CHECK(!early && contacts_of(n).alive(3, n.clock().now()) && n.own_record().node_can_progress(c));
	dead = false;
	for (uint64_t t = t0 + 3 * S; t < t0 + 3 * S + ms_ns(set.failure_timeout_ms) + 2 * S && !dead; t += n.tick_ns()) {
		no0(t);
		n.tick(t);
		dead = c.wait.lost();
	}
	CHECK(dead && !contacts_of(n).alive(3, n.clock().now()) && !n.own_record().node_can_progress(c));
}

// The completed checkpoint, a node's: the greatest a poll told, of any attempt (it belongs to none: it only rises). Its
// storage keeps the checkpoints of it and later, and the attempt's start (CheckpointRetention); the others go
TEST(completed_attempt)
{
	Layout layout = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	Node n(layout, default_link, set, 4, io, io, io, io);	// home shard 0; it stores shards 0 and 1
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
		encode(m, PollMsg{ 1, common, attempt_start(attempt), -1, false, {} });
		n.message(t, std::move(m));
	};
	auto has = [&](int32_t step) { return n.checkpoints().has(1, 1, step); };
	const uint64_t r1 = make_attempt(1, -1), r2 = make_attempt(2, 4);
	poll(2 * S, r1, -1);
	for (int32_t st : { 2, 4, 6 })
		checkpoint(2 * S + 1, 1, st, r1);
	CHECK(has(2) && has(4) && has(6));
	poll(3 * S, r1, 4);
	const NodeRequest &c = n.requests().at(1);
	CHECK(c.completed_checkpoint == 4 && !has(2) && has(4) && has(6));
	poll(4 * S, r2, 4);		// an attempt from 4
	CHECK(c.attempt == r2 && c.completed_checkpoint == 4 && has(4) && has(6));
	poll(5 * S, r2, 6);		// the attempt's start stays
	CHECK(c.completed_checkpoint == 6 && has(4) && has(6));
	poll(6 * S, r1, 2);		// late, of attempt 1: nothing lower
	CHECK(c.completed_checkpoint == 6 && has(4) && has(6));
	poll(7 * S, make_attempt(3, -1), 6);	// an attempt from the empty KV cache: X(1, 4) is kept no more
	CHECK(c.completed_checkpoint == 6 && !has(4) && has(6));
	CHECK(!io.logged("WRONG"));
}

// The locations, Drop: a node keeps every checkpoint it is sent, of any shard, on its shard, storing it or not, and none
// goes when it leaves a shard; a coordinator's poll is answered with them
TEST(checkpoints_leave)
{
	Layout layout = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	Node n(layout, default_link, set, 4, io, io, io, io);	// home shard 0; it stores shards 0 and 1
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
	encode(pm, PollMsg{ 1, -1, -1, -1, false, {} });
	io.out.clear();
	n.message(7 * S, std::move(pm));
	NodeRecord rec;
	std::vector<ValueName> names;
	CHECK(io.out.size() == 1 && read_record(io.out[0].second, rec, names));
	CHECK(rec.shard == 3 && rec.checkpoints == (std::vector<CheckpointEntry>{ { 1, 0, 4, false }, { 1, 1, 2, false }, { 1, 2, 6, false },
										  { 1, 2, 8, false } }));	// none written yet
	CHECK(!io.logged("WRONG"));
}

// The steps a checkpoint is taken at: in the prompt after every checkpoint_every chunks (prompt_checkpoints), at its last
// step and every checkpoint_every tokens after, never at the request's last step; none without checkpoints
TEST(checkpoint_steps)
{
	Layout layout = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.checkpoint_every = 8;
	FakeIo io;
	Node n(layout, default_link, set, 4, io, io, io, io);
	auto steps = [&](int32_t M, int32_t last) {	// a request of M steps of prompt, its last step `last`
		std::vector<int32_t> v;
		for (int32_t i = -1; i <= last + 1; i++)
			if (KvCacheState::checkpoint_step(i, M, last, n.set))
				v.push_back(i);
		return v;
	};
	CHECK(steps(7, 30) == (std::vector<int32_t>{ 6, 14, 22 }));	// steps 0-6 the prompt's chunks: none of 8 before its last
	CHECK(steps(40, 60) == (std::vector<int32_t>{ 7, 15, 23, 31, 39, 47, 55 }));	// 40: after every 8th, and at its last
	set.checkpoint_every = 3;
	CHECK(steps(7, 30) == (std::vector<int32_t>{ 2, 5, 6, 9, 12, 15, 18, 21, 24, 27 }));
	set.prompt_checkpoints = false;
	CHECK(steps(7, 30) == (std::vector<int32_t>{ 6, 9, 12, 15, 18, 21, 24, 27 }));
	set.prompt_checkpoints = true;
	set.checkpoint_every = 0;
	CHECK(steps(7, 30).empty());
}
