// The protocol's tests (main.cpp): checkpoints, the client's side and the node's.
#include "tests/protocol/harness.h"

// C3, C5: the client's common checkpoint, told in its poll; a recomputation from it, or from the empty state
// when the checkpoints of the common checkpoint it told are no longer all heard of
void test_checkpoints_client()
{
	{
		Scene s;
		s.lay.set.checkpoint_every = 8;
		auto who = s.all();
		for (int n = 0; n < 4; n++) {	// every shard's checkpoint at step 0; at step 8 shards 0, 1, 2 only
			who[n].checkpoints = { CheckpointSaid{ 1, n, 0 } };
			if (n < 3)
				who[n].checkpoints.push_back(CheckpointSaid{ 1, n, 8 });
		}
		who[5].checkpoints = { CheckpointSaid{ 2, 3, 8 } };	// another request's
		s.period(2 * S, who);
		CHECK(s.c.common == 0);
		s.period(3 * S, who);
		CHECK(!s.net.of(K_POLL).empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == 0);
		who[7].checkpoints = { CheckpointSaid{ 1, 3, 8 } };	// shard 3's on its other node does as well
		s.period(4 * S, who);
		CHECK(s.c.common == 8 && s.c.counts.recomputations.empty());
		who[2] = s.rec(2, false);
		who[2].checkpoints = { CheckpointSaid{ 1, 2, 0 }, CheckpointSaid{ 1, 2, 8 } };
		who[6] = s.rec(6, false);
		s.period(5 * S, who);
		CHECK(s.c.counts.recomputations.size() == 1 && s.c.attempt == make_attempt(2, 8) && s.net.logged("attempt 2 from step 8"));
	}
	{
		Scene s;
		s.lay.set.checkpoint_every = 8;
		auto who = s.all();
		for (int n = 0; n < 4; n++)
			who[n].checkpoints = { CheckpointSaid{ 1, n, 0 }, CheckpointSaid{ 1, n, 8 } };
		s.period(2 * S, who);
		CHECK(s.c.common == 8);
		// shard 3's checkpoint at step 8 is no longer heard of; its checkpoint at step 0 is, but the nodes that
		// heard of the common checkpoint at step 8 may have dropped theirs
		who[3].checkpoints = { CheckpointSaid{ 1, 3, 0 } };
		who[2] = s.rec(2, false);
		who[2].checkpoints = { CheckpointSaid{ 1, 2, 0 }, CheckpointSaid{ 1, 2, 8 } };
		who[6] = s.rec(6, false);
		s.period(3 * S, who);
		// C3: the common checkpoint belongs to an attempt: the new one's is its start
		CHECK(s.c.counts.recomputations.size() == 1 && s.c.attempt == make_attempt(2, -1) && s.c.common == -1);
		s.period(4 * S, who);
		CHECK(!s.net.of(K_POLL).empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == -1 && p->second.h.attempt == make_attempt(2, -1));
	}
	{	// another client's attempt, followed: its common checkpoint is that attempt's start, and so is the one
		// told in the polls (C3); one told above it would have the nodes drop the checkpoint the attempt
		// starts from
		Scene s;
		s.lay.set.checkpoint_every = 8;
		auto who = s.all();
		for (int n = 0; n < 4; n++)
			who[n].checkpoints = { CheckpointSaid{ 1, n, 0 }, CheckpointSaid{ 1, n, 8 } };
		s.period(2 * S, who);
		CHECK(s.c.common == 8 && s.c.told == 8);
		s.period(3 * S, s.all(make_attempt(2, 0)));
		CHECK(s.c.attempt == make_attempt(2, 0) && s.c.common == 0 && s.c.told == 8 && s.c.counts.recomputations.empty());
		CHECK(!s.net.of(K_POLL).empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == 0 && p->second.h.attempt == make_attempt(2, 0));
		// one from a step beyond the greatest told: told in the polls, it is the greatest told
		s.period(4 * S, s.all(make_attempt(3, 16)));
		CHECK(s.c.attempt == make_attempt(3, 16) && s.c.common == 16 && s.c.told == 16);
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == 16);
	}
	// D2: a checkpoint counts only on a node the shard's nodes pull it from: on the shard, or storing it
	// (nodes n stores shards n mod 4 and n + 1 mod 4). Node 5 is on shard 1 and stores 1 and 2: shard 3's
	// checkpoint it says it has (it was on shard 3 and left) is not counted; on shard 3 it is; so is node 6's,
	// which stores shard 3 from shard 2
	for (int k = 0; k < 3; k++) {
		Scene s;
		s.lay.set.checkpoint_every = 8;
		auto who = s.all();
		for (int n = 0; n < 4; n++) {
			who[n].checkpoints = { CheckpointSaid{ 1, n, 0 } };
			if (n < 3)
				who[n].checkpoints.push_back(CheckpointSaid{ 1, n, 8 });
		}
		const int by = k == 2 ? 6 : 5;
		who[by].checkpoints = { CheckpointSaid{ 1, 3, 8 } };
		if (k == 1)
			who[5].shard = 3;
		s.period(2 * S, who);
		CHECK(s.c.common == (k == 0 ? 0 : 8));
	}
	{	// no checkpoints in the settings: none counted
		Scene s;
		auto who = s.all();
		for (int n = 0; n < 4; n++)
			who[n].checkpoints = { CheckpointSaid{ 1, n, 8 } };
		s.period(2 * S, who);
		CHECK(s.c.common == -1);
	}
}

// C5 (dead_starts): an attempt that started from a checkpoint and found it at a dead end on a shard (a ready node of
// the shard of this attempt without a state, and not saying its state usable: it could not get the checkpoint, C6)
// does not start from it again until a giver not counted then says it has the shard's checkpoint. Without
// dead_starts the next attempt starts from it again.
void test_dead_start()
{
	for (bool on : { true, false }) {
		Scene s;
		s.lay.set.checkpoint_every = 8;
		s.lay.set.dead_starts = on;
		auto with_checkpoints = [&](std::map<int, Record> who) {
			for (int n = 0; n < 4; n++)
				who[n].checkpoints = { CheckpointSaid{ 1, n, 0 }, CheckpointSaid{ 1, n, 8 } };
			return who;
		};
		auto who = s.all();
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(2 * S, with_checkpoints(who));
		CHECK(s.c.counts.recomputations.size() == 1 && s.c.attempt == make_attempt(2, 8) && s.c.common == 8);
		// attempt 2: shard 2's nodes have no state and could not get X(2, 8)
		const uint64_t a2 = make_attempt(2, 8);
		who = s.all(a2);
		who[2] = s.rec(2, false, a2, NO_STATE);
		who[6] = s.rec(6, false, a2, NO_STATE);
		s.period(3 * S, with_checkpoints(who));
		CHECK(s.c.counts.recomputations.size() == 2 && s.net.logged("is at a dead end on shard 2") == on);
		CHECK(s.c.attempt == (on ? make_attempt(3, -1) : make_attempt(3, 8)));	// not from step 0: told 8 (C5)
		if (!on)
			continue;
		CHECK(s.c.dead_starts.size() == 1 && s.c.dead_starts.at(8).at(2) == std::set<int>{ 2 });
		// the same givers: step 8 is not the common checkpoint of attempt 3
		const uint64_t a3 = make_attempt(3, -1);
		s.period(4 * S, with_checkpoints(s.all(a3)));
		CHECK(s.c.common == -1);
		// node 6 (on shard 2) says it has X(2, 8): a giver not counted then
		who = with_checkpoints(s.all(a3));
		who[6].checkpoints = { CheckpointSaid{ 1, 2, 8 } };
		s.period(5 * S, who);
		CHECK(s.c.common == 8 && s.c.counts.recomputations.size() == 2);
	}
	// an attempt that started from the empty state, or whose common checkpoint has risen above its start (its nodes
	// may be taking either): nothing is remembered
	for (int k = 0; k < 2; k++) {
		Scene s;
		s.lay.set.checkpoint_every = 8;
		const uint64_t a = k == 0 ? make_attempt(1, -1) : make_attempt(2, 0);
		auto who = s.all(a);
		for (int n = 0; n < 4; n++)
			who[n].checkpoints = { CheckpointSaid{ 1, n, 0 }, CheckpointSaid{ 1, n, 8 } };
		s.period(2 * S, who);	// following attempt 2 (k 1): its common checkpoint is its start, 0
		who[2] = s.rec(2, false, a, NO_STATE);
		who[2].checkpoints = { CheckpointSaid{ 1, 2, 0 }, CheckpointSaid{ 1, 2, 8 } };
		who[6] = s.rec(6, false, a, NO_STATE);
		s.period(3 * S, who);	// k 1: the common checkpoint rises to 8 first
		CHECK(s.c.counts.recomputations.size() == 1 && s.c.dead_starts.empty() && !s.net.logged("dead end"));
	}
}

// D2, C4: a node keeps a checkpoint only while the shard's nodes would pull it from it: on the shard or storing
// it. Moved off a shard it does not store, it drops that shard's checkpoints; off one it stores, it keeps them.
void test_checkpoints_leave()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.checkpoint_every = 2;
	lay.set.guard = false;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	auto checkpoint = [&](uint64_t t, int from, int q, int32_t step) {
		Snapshot sv;
		sv.M = 1;
		sv.last = 7;
		sv.n_past = 20 + step;
		for (int32_t i = 0; i <= step; i++)
			sv.tokens.push_back({ i, 100 + i });
		sv.blob = std::vector<char>(8, (char)step);
		Msg m = make_msg((uint16_t)K_CHECKPOINT, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = from;
		m.h.to = q;
		m.h.step = (uint32_t)step;
		m.data = pack_snapshot(sv);
		n.message(t, std::move(m));
	};
	auto has = [&](int q, int32_t step) { return n.checkpoints.count(1) && n.checkpoints.at(1).count({ q, step }); };
	checkpoint(2 * S, 1, 1, 2);	// it stores shard 1
	checkpoint(2 * S, 0, 0, 4);	// its shard
	CHECK(has(1, 2) && has(0, 4) && io.flash.size() == 2);
	n.message(3 * S, assign_msg(2, n.record_version, 8, {}));	// to shard 2, which it does not store by the layout
	n.loaded(3 * S + 1, n.load_epoch, true);
	n.stored(3 * S + 2, 2);		// its storage holds shard 2 now, fetched: no node pulls shard 2's checkpoints from it
	CHECK(n.shard == 2 && has(1, 2) && has(0, 4) && io.drops == 0);	// it stores shards 0 and 1 still
	checkpoint(4 * S, 6, 2, 6);	// its shard's, now
	CHECK(has(2, 6) && io.flash.size() == 3);
	n.message(5 * S, assign_msg(3, n.record_version, 8, {}));	// to shard 3: off shard 2, which it does not store
	n.loaded(5 * S + 1, n.load_epoch, true);
	CHECK(n.shard == 3 && !has(2, 6) && has(1, 2) && has(0, 4) && io.drops == 1 && io.flash.size() == 2);
	checkpoint(6 * S, 6, 2, 8);	// shard 2's: neither on it nor storing it, it keeps none
	CHECK(!has(2, 8) && io.flash.size() == 2);
	// a client's poll is answered with the checkpoints it keeps
	Msg pm = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
	pm.h.attempt = make_attempt(1, -1);
	pm.h.src = 8;
	pm.h.step = 1;
	pm.h.pos = -1;
	io.out.clear();
	n.message(7 * S, std::move(pm));
	Record rec;
	std::vector<Name> names;
	CHECK(io.out.size() == 1 && unpack_record(io.out[0].second.data, rec, names));
	CHECK(rec.shard == 3 && rec.checkpoints == (std::vector<CheckpointSaid>{ { 1, 0, 4 }, { 1, 1, 2 } }));
	n.message(8 * S, assign_msg(0, n.record_version, 8, {}));	// back home: off shard 3, which it does not store
	n.loaded(8 * S + 1, n.load_epoch, true);
	CHECK(n.shard == 0 && has(1, 2) && has(0, 4) && io.drops == 1);
	CHECK(!io.logged("WRONG"));
}

// C3: a node's common checkpoint belongs to an attempt: a new attempt's is its start; a late poll of an older
// attempt neither raises it nor drops a checkpoint
void test_common_attempt()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.checkpoint_every = 2;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	auto checkpoint = [&](uint64_t t, int q, int32_t step, uint64_t attempt) {
		Snapshot sv;
		sv.M = 1;
		sv.last = 7;
		sv.n_past = 20 + step;
		for (int32_t i = 0; i <= step; i++)
			sv.tokens.push_back({ i, 100 + i });
		sv.blob = std::vector<char>(8, (char)step);
		Msg m = make_msg((uint16_t)K_CHECKPOINT, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 1;
		m.h.to = q;
		m.h.step = (uint32_t)step;
		m.data = pack_snapshot(sv);
		n.message(t, std::move(m));
	};
	auto poll = [&](uint64_t t, uint64_t attempt, int32_t common) {
		Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 8;
		m.h.step = 1;
		m.h.pos = common;
		n.message(t, std::move(m));
	};
	const uint64_t r1 = make_attempt(1, -1), r2 = make_attempt(2, -1);
	poll(2 * S, r1, 4);
	CHECK(n.requests.at(1).checkpoints.common == 4 && n.fetch_step(n.requests.at(1)) == 4);
	poll(3 * S, r2, -1);
	const RequestState &c = n.requests.at(1);
	CHECK(c.attempt == r2 && c.checkpoints.common == -1 && n.fetch_step(c) == -1 && c.state.held && c.state.done == -1);
	checkpoint(4 * S, 1, 2, r2);
	CHECK(n.checkpoints.at(1).count({ 1, 2 }));
	poll(5 * S, r1, 4);		// late, of attempt 1
	CHECK(c.checkpoints.common == -1 && n.checkpoints.at(1).count({ 1, 2 }));
	poll(6 * S, r2, 2);
	CHECK(c.checkpoints.common == 2 && n.checkpoints.at(1).count({ 1, 2 }));
}

// Checkpoints, a node: it keeps the checkpoints of the shards it stores; tells them in answer to a
// poll; drops those older than the common checkpoint it hears; starts an attempt from its own checkpoint; pulls
// one it has not (its record says usable meanwhile); finds a dead end when every node there that
// can hold it says it has not
void test_checkpoints_node()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.checkpoint_every = 2;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	auto checkpoint = [&](uint64_t t, int from, int q, int32_t step, uint64_t attempt, uint32_t req_id = 1) {
		Snapshot sv;
		sv.M = 1;
		sv.last = 7;
		sv.n_past = 20 + step;
		for (int32_t i = 0; i <= step; i++)
			sv.tokens.push_back({ i, 100 + i });
		sv.blob = std::vector<char>(8, (char)step);
		Msg m = make_msg((uint16_t)K_CHECKPOINT, req_id, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = from;
		m.h.to = q;
		m.h.step = (uint32_t)step;
		m.data = pack_snapshot(sv);
		n.message(t, std::move(m));
	};
	auto poll = [&](uint64_t t, uint64_t attempt, int32_t common, uint32_t req_id = 1) {
		Msg m = make_msg((uint16_t)K_POLL, req_id, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 8;
		m.h.step = 1;
		m.h.pos = common;
		io.out.clear();
		n.message(t, std::move(m));
	};
	const uint64_t r1 = make_attempt(1, -1);
	checkpoint(2 * S, 1, 1, 2, r1);	// it stores shard 1
	checkpoint(2 * S, 2, 2, 2, r1);	// not shard 2's
	checkpoint(2 * S, 0, 0, 4, r1);
	checkpoint(2 * S, 0, 0, 3, r1, 2);	// another request's
	CHECK(n.checkpoints.at(1).count({ 1, 2 }) && n.checkpoints.at(1).count({ 0, 4 }) && !n.checkpoints.at(1).count({ 2, 2 }) && io.flash.size() == 3);
	poll(3 * S, r1, -1);	// a client's poll is answered with the checkpoints of its request
	Record rec;
	std::vector<Name> names;
	CHECK(io.out.size() == 1 && unpack_record(io.out[0].second.data, rec, names));
	CHECK(rec.checkpoints == (std::vector<CheckpointSaid>{ { 1, 0, 4 }, { 1, 1, 2 } }) && rec.requests.size() == 2);
	poll(3 * S, r1, -1, 2);
	CHECK(io.out.size() == 1 && unpack_record(io.out[0].second.data, rec, names));
	CHECK(rec.checkpoints == (std::vector<CheckpointSaid>{ { 2, 0, 3 } }));
	poll(4 * S, r1, 4);		// the common checkpoint: step 4
	CHECK(n.checkpoints.at(1).size() == 1 && io.drops == 1 && n.requests.at(1).checkpoints.common == 4);
	checkpoint(4 * S, 1, 1, 2, r1);	// older than the common checkpoint: not kept
	CHECK(n.checkpoints.at(1).size() == 1);
	// D3: a checkpoint pulled is read from the storage once for the nodes that pull it meanwhile, sent to each when
	// read; while it is read nobody is told it is not here: each is answered with the node's record, with no "no"
	// (it may not have heard of this node, which is not near it: it is not gone)
	const uint64_t given = n.counts.checkpoints_answered;
	auto pull_checkpoint = [&](uint64_t t, int from, int32_t step = 4, uint64_t attempt = make_attempt(1, -1)) {
		Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = from;
		m.data = pack_names({ Name{ V_CHECKPOINT, 0, 0, step } });
		n.message(t, std::move(m));
	};
	auto sent = [&](int to) {
		int k = 0;
		for (const auto &[x, m] : io.out)
			k += x == to && m.h.type == K_CHECKPOINT && m.h.step == 4;
		return k;
	};
	auto coming = [&](int to) {	// its record, with no "no"
		int k = 0;
		for (const auto &[x, m] : io.out) {
			Record r;
			std::vector<Name> v;
			k += x == to && m.h.type == K_RECORD && why_of(m) == REC_NO && unpack_record(m.data, r, v) && v.empty();
		}
		return k;
	};
	io.out.clear();
	pull_checkpoint(4 * S + 1, 5);
	CHECK(io.reads.size() == 1 && io.out.size() == 1 && coming(5) == 1);
	pull_checkpoint(4 * S + 1, 5);
	pull_checkpoint(4 * S + 1, 6);
	CHECK(io.reads.size() == 1 && io.out.size() == 3 && coming(5) == 2 && coming(6) == 1);
	// one pulled through another node (3 through 2) is sent it the same way, as an answer given at once is: where
	// the pull did not come, a connection may not work (the two cut from each other, both reaching the rest)
	{
		Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 3;
		m.data = pack_names({ Name{ V_CHECKPOINT, 0, 0, 4 } });
		Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
		w.h.src = 2;
		w.h.pos = 4;
		w.data = pack_inner(m);
		n.message(4 * S + 1, std::move(w));
	}
	CHECK(io.reads.size() == 1 && io.out.size() == 4 && n.via == -1);
	io.out.clear();
	io.give_reads(n, 4 * S + 2);
	int through = 0;
	for (const auto &[x, m] : io.out) {
		Msg inner;
		through += x == 2 && m.h.type == K_RELAY && m.h.pos == 3 && unpack_inner(m.data, inner) && inner.h.type == K_CHECKPOINT &&
			   inner.h.step == 4;
	}
	CHECK(io.out.size() == 3 && sent(5) == 1 && sent(6) == 1 && sent(3) == 0 && through == 1 &&
	      n.counts.checkpoints_answered == given + 3 && n.reading.empty());
	// D3: a checkpoint given is not read and sent again to the same node while it is on its way, nor said not to
	// be here (its record says it is there); to another node it is
	io.out.clear();
	pull_checkpoint(4 * S + 3, 5);
	CHECK(io.reads.empty() && io.out.size() == 1 && coming(5) == 1);
	pull_checkpoint(4 * S + lay.ns(lay.set.wait_in_ms) - MS, 5);
	CHECK(io.reads.empty() && io.out.size() == 2 && coming(5) == 2);
	pull_checkpoint(4 * S + lay.ns(lay.set.wait_in_ms) + 10 * MS, 5);
	pull_checkpoint(4 * S + lay.ns(lay.set.wait_in_ms) + 10 * MS, 7);
	io.give_reads(n, 4 * S + lay.ns(lay.set.wait_in_ms) + 11 * MS);
	CHECK(sent(5) == 1 && sent(7) == 1 && n.counts.checkpoints_answered == given + 5);
	// an attempt from step 4: its own checkpoint, read off the loop; usable meanwhile
	poll(5 * S, make_attempt(2, 4), 4);
	const RequestState &c = n.requests.at(1);
	CHECK(!c.state.held && n.said_usable(c) && io.reads.size() == 1 && io.restores == 0);
	bool pulls_it = false;				// it has it: it does not pull it from the others
	for (uint64_t t = 5 * S + 1; t < 6 * S; t += n.tick_ns()) {
		io.out.clear();
		n.tick(t);
		for (const auto &[to, m] : io.out)
			pulls_it = pulls_it || (m.h.type == K_PULL && unpack_names(m.data, names) && !names.empty() && names[0].kind == V_CHECKPOINT);
	}
	CHECK(io.reads.size() == 1 && !pulls_it);	// read once
	io.give_reads(n, 6 * S - 1);
	CHECK(c.state.held && c.state.done == 4 && c.state.n_past == 24 && io.restores == 1 && c.kept.ys.size() == 5 && c.kept.ys.at(4).token == 104);
	CHECK(c.heard.top == 4 && io.logged("starts from its own checkpoint at step 4"));
	// an attempt from step 6, which it has not: it pulls it, and its record says usable meanwhile
	poll(6 * S, make_attempt(3, 6), 4);
	CHECK(!c.state.held && n.fetching(c) && n.said_usable(c));
	std::set<int> pulled;
	for (uint64_t t = 6 * S; t < 7 * S; t += n.tick_ns()) {
		io.out.clear();
		n.tick(t);
		for (const auto &[to, m] : io.out)
			if (m.h.type == K_PULL && unpack_names(m.data, names) && names == std::vector<Name>{ Name{ V_CHECKPOINT, 0, 0, 6 } })
				pulled.insert(to);
	}
	// of the givers (0, 3, 7: the nodes that store shard 0) those there, 3 and 7 (0 not heard for 4 s): the first by
	// ask_order alone (one pull in this second: the next is at 7 s)
	CHECK(pulled == (std::set<int>{ 3 }));
	checkpoint(7 * S, 0, 0, 6, make_attempt(3, 6));
	CHECK(c.state.held && c.state.done == 6 && io.restores == 2 && n.checkpoints.at(1).count({ 0, 6 }) && io.logged("starts from node 0's checkpoint at step 6"));
	// an attempt from step 8: node 0, the only one heard from, has not got it: a dead end
	poll(8 * S, make_attempt(4, 8), 4);
	CHECK(n.said_usable(c) && !c.state.held);
	Msg no = make_msg((uint16_t)K_RECORD, 1, 0, 0, 0);
	no.h.flags = REC_NO;
	no.h.src = 0;
	Record r0;
	r0.shard = 0;
	r0.ready = true;
	r0.version = 1u << 20;
	r0.counter = 1;
	r0.requests = { Said{ 1, make_attempt(4, 8), NO_STATE, false } };
	bool stuck = false;
	for (uint64_t t = 8 * S; t < 12 * S && !stuck; t += n.tick_ns()) {
		n.tick(t);
		if (!n.requests.at(1).wait.no.empty() || t > 9 * S) {
			r0.counter++;
			no.data = pack_record(r0, { Name{ V_CHECKPOINT, 0, 0, 8 } });
			n.message(t, Msg(no));
		}
		stuck = c.wait.stuck;
	}
	CHECK(stuck && !n.said_usable(c) && io.logged("a dead end"));
	// a checkpoint that cannot be read: forgotten, and nothing sent when that is found
	io.flash.erase({ 1, 0, 6 });
	io.out.clear();
	pull_checkpoint(12 * S, 5, 6, make_attempt(4, 8));
	CHECK(io.reads.size() == 1 && io.out.size() == 1 && coming(5) == 1);
	io.out.clear();
	io.give_reads(n, 12 * S + 1);
	CHECK(io.out.empty() && !n.checkpoints.at(1).count({ 0, 6 }) && io.logged("its checkpoint of shard 0 at step 6 cannot be read"));
	// one read but not whole (its tokens cut off): forgotten as one that cannot be read, here and in the storage
	io.flash[{ 1, 0, 7 }] = std::vector<char>(20, 0);
	io.flash[{ 1, 0, 7 }][12] = 9;	// 9 tokens, none there
	n.checkpoints[1][{ 0, 7 }] = 12 * S;
	const int drops = io.drops;
	io.out.clear();
	pull_checkpoint(12 * S + 2, 5, 7, make_attempt(4, 8));
	CHECK(io.reads.size() == 1 && io.out.size() == 1 && coming(5) == 1);
	io.out.clear();
	io.give_reads(n, 12 * S + 3);
	CHECK(io.out.empty() && !n.checkpoints.at(1).count({ 0, 7 }) && io.drops == drops + 1 && !io.flash.count({ 1, 0, 7 }) &&
	      io.logged("its checkpoint of shard 0 at step 7 cannot be read whole"));
	// A dead end waits for the answers to settle. An attempt from step 10: node 0's "no" comes long after the node
	// pulled from everyone (as after a cut); node 3, not heard of before, answers a moment later that it has the
	// checkpoint and sends it later: no dead end while it is there. Heard no more, it is gone and the dead end comes.
	poll(13 * S, make_attempt(5, 10), 4);
	CHECK(!c.state.held && n.fetching(c) && n.said_usable(c) && !n.there(3));
	const uint64_t t0 = 15 * S, half = lay.ns(lay.set.wait_in_ms) / 2;
	for (uint64_t t = 13 * S; t < t0; t += n.tick_ns())
		n.tick(t);
	CHECK(!c.wait.stuck && c.wait.t_wide && c.wait.t_wide + lay.ns(lay.set.wait_in_ms) < t0 && !n.there(0));
	r0.requests = { Said{ 1, make_attempt(5, 10), NO_STATE, false } };
	auto no0 = [&](uint64_t t) {
		r0.counter++;
		no.data = pack_record(r0, { Name{ V_CHECKPOINT, 0, 0, 10 } });
		n.message(t, Msg(no));
	};
	no0(t0);
	bool early = false;
	for (uint64_t t = t0; t < t0 + half; t += n.tick_ns()) {
		n.tick(t);
		early = early || c.wait.stuck;
	}
	CHECK(!early && n.there(0) && n.said_usable(c));	// the answers have not settled
	Record r3 = r0;
	r3.shard = 3;
	Msg rec3 = make_msg((uint16_t)K_RECORD, 1, 0, 0, 0);
	rec3.h.flags = REC_NO;
	rec3.h.src = 3;
	for (uint64_t t = t0 + half; t < t0 + 3 * S; t += n.tick_ns()) {	// each pull answered by both
		no0(t);
		r3.counter++;
		rec3.data = pack_record(r3, {});
		n.message(t, Msg(rec3));
		n.tick(t);
		early = early || c.wait.stuck;
	}
	CHECK(!early && n.there(3) && n.said_usable(c));
	stuck = false;
	for (uint64_t t = t0 + 3 * S; t < t0 + 3 * S + lay.ns(lay.set.gone_ms) + 2 * S && !stuck; t += n.tick_ns()) {
		no0(t);
		n.tick(t);
		stuck = c.wait.stuck;
	}
	CHECK(stuck && !n.there(3) && !n.said_usable(c));
}

// A state dropped while the snapshot for a checkpoint was being taken (here: a new attempt): that
// checkpoint is not taken when the node comes to the step again, in an attempt whose common
// checkpoint is beyond it (C1)
// C6 and whom it is asked of: a checkpoint pulled is asked of one giver at a time, by ask_order: the one on the
// shard (it took it) first; one that says it has not it has the next asked at once; one that says nothing, one
// more at the next pull; every giver that said it has not: a dead end, as when all were asked at once. With no
// giver there, every giver is asked.
void test_checkpoint_asked()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.checkpoint_every = 2;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// home shard 0; the givers of shard 0's: 0 on it, 3 and 7 that store it (on shard 3)
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	const uint64_t a = make_attempt(2, 6);	// an attempt from step 6, whose checkpoint node 4 has not
	Msg p = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
	p.h.attempt = a;
	p.h.src = 8;
	p.h.step = 1;
	p.h.pos = -1;
	n.message(2 * S, std::move(p));
	const RequestState &c = n.requests.at(1);
	CHECK(n.fetching(c));
	uint64_t counter = 0;
	auto tell = [&](uint64_t t, int x, int32_t q, const std::vector<Name> &no = {}) {	// x's record (and its "no")
		Record r;
		r.shard = q;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { Said{ 1, a, 6, true } };
		Msg m = make_msg((uint16_t)K_RECORD, no.empty() ? 0 : 1, 0, 0, 0);
		m.h.flags = no.empty() ? REC_PERIODIC : REC_NO;
		m.h.attempt = a;
		m.h.src = x;
		m.data = pack_record(r, no);
		n.message(t, std::move(m));
	};
	tell(2 * S + 1, 0, 0);
	tell(2 * S + 1, 3, 3);
	tell(2 * S + 1, 7, 3);
	const Name x6{ V_CHECKPOINT, 0, 0, 6 };
	std::vector<Name> names;
	auto asked = [&]() {		// whom it asked for the checkpoint since the last look
		std::set<int> to;
		for (const auto &[x, m] : io.out)
			if (m.h.type == K_PULL && unpack_names(m.data, names) && names == std::vector<Name>{ x6 })
				to.insert(x);
		io.out.clear();
		return to;
	};
	uint64_t t = 2 * S + 1;
	std::set<int> first;
	for (; t < 4 * S && first.empty(); t += n.tick_ns()) {
		n.tick(t);
		first = asked();
	}
	CHECK(first == (std::set<int>{ 0 }));	// the one on shard 0 alone
	tell(t, 0, 0, { x6 });			// it has not: the next, 3 (7 pushes shard 3's output, by the records)
	std::set<int> next;
	for (uint64_t t2 = t; t2 <= t + 2 * n.tick_ns(); t2 += n.tick_ns()) {
		n.tick(t2);
		const std::set<int> s2 = asked();
		next.insert(s2.begin(), s2.end());
	}
	CHECK(next == (std::set<int>{ 3 }));
	t += 2 * n.tick_ns();
	std::set<int> later;			// 3 says nothing: at the next pull, 3 again and 7
	for (; t < 5 * S && later.size() < 2; t += n.tick_ns()) {
		n.tick(t);
		later = asked();
	}
	CHECK(later == (std::set<int>{ 3, 7 }));
	tell(t, 3, 3, { x6 });
	tell(t, 7, 3, { x6 });
	bool stuck = false;
	for (; t < 7 * S && !stuck; t += n.tick_ns()) {
		n.tick(t);
		if (t % S < n.tick_ns())	// their records go on, as each period
			for (int x : { 0, 3, 7 })
				tell(t, x, x == 0 ? 0 : 3);
		stuck = c.wait.stuck;
	}
	CHECK(stuck && io.logged("a dead end"));
	// no giver there (none heard): every giver asked, as before
	FakeIo io2;
	NodeProtocol n2(lay, 4, io2);
	n2.start(1 * S, 1, lay.stores[4]);
	n2.loaded(1 * S + 1, n2.load_epoch, true);
	Msg p2 = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
	p2.h.attempt = a;
	p2.h.src = 8;
	p2.h.step = 1;
	p2.h.pos = -1;
	n2.message(2 * S, std::move(p2));
	std::set<int> all;
	for (t = 2 * S + 1; t < 4 * S && all.empty(); t += n2.tick_ns()) {
		n2.tick(t);
		for (const auto &[x, m] : io2.out)
			if (m.h.type == K_PULL && unpack_names(m.data, names) && names == std::vector<Name>{ x6 })
				all.insert(x);
		io2.out.clear();
	}
	CHECK(all == (std::set<int>{ 0, 3, 7 }));
}

void test_checkpoint_of_dropped_state()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	lay.set.checkpoint_every = 2;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// shard 0: stage 0
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	Request q;		// a prompt of one token (step 0); the client has the tokens of steps 0 .. 4
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	q.have = { 70, 71, 72, 73, 74 };
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
	RequestState &c = n.requests.at(1);
	uint64_t t = 2 * S;
	auto done = [&](int32_t step) {
		Done d;
		d.hidden = { 1 };
		n.done(++t, n.load_epoch, 1, c.state.version, step, std::move(d));
	};
	auto poll = [&](uint64_t attempt, int32_t common) {
		Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 8;
		m.h.step = 1;
		m.h.pos = common;
		n.message(++t, std::move(m));
		n.tick(++t);
	};
	done(0);	// a checkpoint step: its snapshot, then the checkpoint
	CHECK(io.snapshots == 1 && c.checkpoints.taking == 0);
	n.snapshot_ready(++t, n.load_epoch, 1, c.state.version, c.state.n_past, std::vector<char>(8, 0));
	CHECK(io.flash.count({ 1, 0, 0 }) && c.computing.on && c.computing.step == 1);
	done(1);
	done(2);	// the next checkpoint's snapshot is being taken ...
	CHECK(io.snapshots == 2 && c.transfer.snapping && c.checkpoints.taking == 2);
	poll(make_attempt(2, -1), -1);	// ... when another attempt, from the empty state, drops the state
	CHECK(c.attempt == make_attempt(2, -1) && !c.transfer.snapping && c.computing.on && c.computing.step == 0);
	poll(make_attempt(2, -1), 4);	// the common checkpoint of this attempt: step 4
	CHECK(c.checkpoints.common == 4 && io.flash.empty());
	done(0);
	done(1);
	done(2);	// older than the common checkpoint: no checkpoint
	CHECK(io.snapshots == 2 && !c.transfer.snapping && c.computing.on && c.computing.step == 3);
	CHECK(!io.logged("WRONG"));
}

// A node starts with the checkpoints its storage holds; an attempt from a checkpoint's step starts from it,
// and the node tells its clients it has it
void test_start_with_checkpoints()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	FakeIo io;
	Snapshot sv;
	sv.M = 1;
	sv.last = 7;
	sv.n_past = 26;
	for (int32_t i = 0; i <= 6; i++)
		sv.tokens.push_back({ i, 100 + i });
	sv.blob = std::vector<char>(8, 6);
	io.flash[{ 1, 0, 6 }] = pack_snapshot(sv);
	NodeProtocol n(lay, 4, io);
	n.start(1 * S, 2, lay.stores[4], { CheckpointHeld{ 1, 0, 6, 1 * S } });
	CHECK(n.checkpoints.count(1) && n.checkpoints.at(1).count({ 0, 6 }) && n.incarnation == 2 && n.record_version == (uint64_t)2 << 32);
	n.loaded(1 * S + 1, n.load_epoch, true);
	Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
	m.h.attempt = make_attempt(3, 6);
	m.h.src = 8;
	m.h.step = 1;
	m.h.pos = 6;
	n.message(2 * S, std::move(m));
	const RequestState &c = n.requests.at(1);
	io.give_reads(n, 2 * S + 1);
	CHECK(c.state.held && c.state.done == 6 && c.state.n_past == 26 && io.restores == 1 && c.kept.ys.size() == 7 && c.kept.ys.at(6).token == 106);
	CHECK(io.logged("request 1: starts from its own checkpoint at step 6"));
	Record rec;
	std::vector<Name> names;
	bool said = false;
	for (const auto &[x, o] : io.out)
		if (x == 8 && o.h.type == K_RECORD && why_of(o) == REC_POLL && unpack_record(o.data, rec, names))
			said = rec.checkpoints == (std::vector<CheckpointSaid>{ { 1, 0, 6 } });
	CHECK(said);
	// a checkpoint read that comes when it is no longer the one to start from (here an attempt from the empty
	// state came meanwhile) is not taken
	auto poll = [&](uint64_t t, uint64_t attempt, int32_t common) {
		Msg p = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		p.h.attempt = attempt;
		p.h.src = 8;
		p.h.step = 1;
		p.h.pos = common;
		n.message(t, std::move(p));
	};
	poll(3 * S, make_attempt(4, 6), 6);
	CHECK(!c.state.held && io.reads.size() == 1);
	poll(3 * S + 1, make_attempt(5, -1), -1);
	CHECK(c.state.held && c.state.done == -1);
	io.give_reads(n, 3 * S + 2);
	CHECK(io.restores == 1 && c.state.held && c.state.done == -1 && n.reading.empty());
	// ... one without a state in the middle of an attempt, with its own checkpoint to start from, says its state is
	// usable while it is read, as it will once started from it
	RequestState &w = n.requests.at(1);
	w.heard.top = 6;			// the last stage is at step 6
	n.lost(4 * S, n.load_epoch, 1, w.state.version);
	CHECK(!w.state.held && !n.fetching(w) && n.said_usable(w));
	n.tick(4 * S + 1);
	CHECK(io.reads.size() == 1 && n.said_usable(w));
	io.give_reads(n, 4 * S + 2);
	CHECK(w.state.held && w.state.done == 6 && io.restores == 2);
}

// quiet_waits, C3 and C5: shard 3's checkpoints are on node 3 alone, which answers until 2 s (heard at 1.5 s), when the
// common checkpoint is 8. Shard 2's nodes have no usable state from 5 s: the start would be step 8 with node 3 there and
// the empty state without it (told 8), so the recomputation waits for node 3, gone at 6 s, and starts from the empty
// state. Off: from step 8 at 5 s, which nobody but node 3 holds.
void test_quiet_giver()
{
	for (bool on : { true, false }) {
		Scene s;
		s.lay.set.checkpoint_every = 8;
		s.lay.set.quiet_waits = on;
		auto with_checkpoints = [&](std::map<int, Record> who) {
			for (int n = 0; n < 4; n++)
				if (who.count(n))
					who[n].checkpoints = { CheckpointSaid{ 1, n, 0 }, CheckpointSaid{ 1, n, 8 } };
			return who;
		};
		auto who = s.all();
		s.period(2 * S, with_checkpoints(who));
		CHECK(s.c.common == 8);
		who.erase(3);
		for (int t = 3; t <= 4; t++)
			s.period(t * S, with_checkpoints(who));
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(5 * S, with_checkpoints(who));
		CHECK(s.c.counts.recomputations.size() == (on ? 0u : 1u) && s.c.common == 8);
		if (!on) {
			CHECK(s.c.attempt == make_attempt(2, 8));
			continue;
		}
		s.period(6 * S, with_checkpoints(who));
		CHECK(s.c.counts.recomputations.size() == 1 && s.c.attempt == make_attempt(2, -1));
	}
}
