// The protocol's tests (main.cpp): checkpoints, the client's side and the node's.
#include "tests/protocol/harness.h"

// C3, C5: the client's common checkpoint, told in its poll with the level below; a recomputation from it, or from
// the empty state when it is older than the greatest level below told (without two_levels: the greatest told)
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
		CHECK(s.c.common == 8 && s.c.below == 0 && s.c.counts.recomputations.empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == 8 && p->second.h.aux == 0);
		// shard 2's nodes cannot go on from step 10, past every checkpoint of shard 2 (C6: nothing to take)
		who[2] = s.rec(2, false, make_attempt(1, -1), 10);
		who[2].checkpoints = { CheckpointSaid{ 1, 2, 0 }, CheckpointSaid{ 1, 2, 8 } };
		who[6] = s.rec(6, false, make_attempt(1, -1), 10);
		s.period(5 * S, who);
		CHECK(s.c.counts.recomputations.size() == 1 && s.c.attempt == make_attempt(2, 8) && s.net.logged("attempt 2 from step 8"));
		CHECK(s.c.common == 8 && s.c.below == 8);
	}
	// the common checkpoint rises 0, 8, 16; shard 3's checkpoints at 8 and 16 are no longer heard of. Two levels:
	// the nodes keep what is not older than the level below told, 8: a recomputation starts from 8, or, with
	// shard 3's at step 0 only, from the empty state. One level: they keep 16 only, and it starts from the empty
	// state
	for (int k = 0; k < 3; k++) {
		Scene s;
		s.lay.set.checkpoint_every = 8;
		s.lay.set.two_levels = k < 2;
		auto who = s.all();
		for (int st : { 0, 8, 16 }) {
			for (int n = 0; n < 4; n++)
				who[n].checkpoints.push_back(CheckpointSaid{ 1, n, st });
			s.period((2 + st / 8) * S, who);
			CHECK(s.c.common == st);
		}
		CHECK(s.c.below == 8 && s.c.told_below == 8 && s.c.told == 16);
		who[3].checkpoints = { CheckpointSaid{ 1, 3, 0 } };
		if (k == 0)
			who[3].checkpoints.push_back(CheckpointSaid{ 1, 3, 8 });
		for (int n : { 2, 6 }) {	// stuck past every checkpoint of shard 2
			who[n] = s.rec(n, false, make_attempt(1, -1), 20);
			who[n].checkpoints = { CheckpointSaid{ 1, 2, 0 }, CheckpointSaid{ 1, 2, 8 } };
		}
		s.period(5 * S, who);
		const int32_t from = k == 0 ? 8 : -1;
		// C3: the common checkpoint belongs to an attempt: the new one's is its start, and so is the level below
		CHECK(s.c.counts.recomputations.size() == 1 && s.c.attempt == make_attempt(2, from) && s.c.common == from &&
		      s.c.below == from);
		s.period(6 * S, who);
		CHECK(!s.net.of(K_POLL).empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == from && p->second.h.aux == from && p->second.h.attempt == make_attempt(2, from));
	}
	// said_written: a checkpoint its storage has not written yet does not make the common checkpoint
	for (int w = 0; w < 2; w++) {
		Scene s;
		s.lay.set.checkpoint_every = 8;
		s.lay.set.said_written = w;
		auto who = s.all();
		for (int n = 0; n < 4; n++)
			who[n].checkpoints = { CheckpointSaid{ 1, n, 0 }, CheckpointSaid{ 1, n, 8, n != 1 } };
		s.period(2 * S, who);
		CHECK(s.c.common == (w ? 0 : 8));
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
			CHECK(p->second.h.pos == 0 && p->second.h.aux == 0 && p->second.h.attempt == make_attempt(2, 0));
		// one from a step beyond the greatest told: told in the polls, it is the greatest told
		s.period(4 * S, s.all(make_attempt(3, 16)));
		CHECK(s.c.attempt == make_attempt(3, 16) && s.c.common == 16 && s.c.told == 16);
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == 16 && p->second.h.aux == 16);
	}
	// D2: a checkpoint counts on any node that holds it (holders_give). Without it, only on a node the shard's
	// nodes pull it from: on the shard, or storing it (nodes n stores shards n mod 4 and n + 1 mod 4). Node 5 is
	// on shard 1 and stores 1 and 2: shard 3's checkpoint it says it has (it was on shard 3 and left) is not
	// counted; on shard 3 it is; so is node 6's, which stores shard 3 from shard 2
	for (int k = 0; k < 6; k++) {
		Scene s;
		s.lay.set.checkpoint_every = 8;
		s.lay.set.holders_give = k >= 3;
		auto who = s.all();
		for (int n = 0; n < 4; n++) {
			who[n].checkpoints = { CheckpointSaid{ 1, n, 0 } };
			if (n < 3)
				who[n].checkpoints.push_back(CheckpointSaid{ 1, n, 8 });
		}
		const int by = k % 3 == 2 ? 6 : 5;
		who[by].checkpoints = { CheckpointSaid{ 1, 3, 8 } };
		if (k % 3 == 1)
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
// does not start from it again until a holder not counted then says it has the shard's checkpoint. Without
// dead_starts the next attempt starts from it again. The client's count alone (k 0, 1): without the holders it
// tells (holders_give), which have the shard's nodes say the dead end themselves (test_holders_told). With them
// from attempt 2 on (k 2), the shard's nodes find the holders told at a dead end, and the holders it remembers
// for the start are those it counts, node 0 off the layout too
void test_dead_start()
{
	for (int k = 0; k < 3; k++) {
		const bool on = k != 1, give = k == 2;
		Scene s;
		s.lay.set.checkpoint_every = 8;
		s.lay.set.dead_starts = on;
		s.lay.set.holders_give = false;
		auto with_checkpoints = [&](std::map<int, Record> who) {
			for (int n = 0; n < 4; n++)
				who[n].checkpoints = { CheckpointSaid{ 1, n, 0 }, CheckpointSaid{ 1, n, 8 } };
			if (give)
				who[0].checkpoints.push_back(CheckpointSaid{ 1, 2, 8 });
			return who;
		};
		auto who = s.all();
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(2 * S, with_checkpoints(who));
		CHECK(s.c.counts.recomputations.size() == 1 && s.c.attempt == make_attempt(2, 8) && s.c.common == 8);
		// attempt 2: shard 2's nodes have no state and could not get X(2, 8)
		s.lay.set.holders_give = give;
		const uint64_t a2 = make_attempt(2, 8);
		who = s.all(a2);
		who[2] = s.rec(2, false, a2, NO_STATE);
		who[6] = s.rec(6, false, a2, NO_STATE);
		uint64_t t = 3;
		if (give) {	// told the holders of X(2, 8) in this poll, they say in the next that they pull none
			s.period(t++ * S, with_checkpoints(who));
			CHECK(s.c.counts.recomputations.size() == 1 && s.c.listed.count(2) && s.c.listed.count(6));
		}
		s.period(t++ * S, with_checkpoints(who));
		CHECK(s.c.counts.recomputations.size() == 2 && s.net.logged("is at a dead end on shard 2") == on);
		CHECK(s.c.attempt == (on ? make_attempt(3, -1) : make_attempt(3, 8)));	// not from step 0: told 8 (C5)
		if (!on)
			continue;
		CHECK(s.c.dead_starts.size() == 1 && s.c.dead_starts.at(8).at(2) == (give ? std::set<int>{ 0, 2 } : std::set<int>{ 2 }));
		// the same holders: step 8 is not the common checkpoint of attempt 3
		const uint64_t a3 = make_attempt(3, -1);
		s.period(t++ * S, with_checkpoints(s.all(a3)));
		CHECK(s.c.common == -1);
		// node 6 (on shard 2) says it has X(2, 8): a holder not counted then
		who = with_checkpoints(s.all(a3));
		who[6].checkpoints = { CheckpointSaid{ 1, 2, 8 } };
		s.period(t * S, who);
		CHECK(s.c.common == 8 && s.c.counts.recomputations.size() == 2);
	}
	// an attempt that started from the empty state, or whose common checkpoint has risen above its start (its nodes
	// may be taking either): nothing is remembered. Without the empty state as a checkpoint: with it, a node without
	// a state in an attempt from -1 takes it, and the shard is not broken
	for (int k = 0; k < 2; k++) {
		Scene s;
		s.lay.set.checkpoint_every = 8;
		s.lay.set.holders_give = s.lay.set.empty_checkpoint = false;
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

// C2 (holders_give): to a node without a usable state the client tells, in its poll, the holders of its shard's
// checkpoints from past the node's state to C6's bound (the farthest held by another node and the next lower, 8
// each, those that answered its latest poll first, written or not), and the last stage's step it knows (aux2). R10
// counts the state such a node would take. C5 (dead_ends): a node told holders that says no usable state and not
// that it pulls one has found them at a dead end: remembered until a holder not among them says it has it.
void test_holders_told()
{
	{
		Scene s;
		s.lay.set.checkpoint_every = 8;
		auto who = s.all();
		for (int n : { 3, 7 })	// the last stage's shard 3 is at step 2 (the request's steps: 0 to 3)
			who[n] = s.rec(n, true, make_attempt(1, -1), 2);
		who[2] = s.rec(2, false, make_attempt(1, -1), 0);	// shard 2: node 2 cannot go on from 0, node 6 can
		who[6] = s.rec(6, true, make_attempt(1, -1), 2);
		who[0].checkpoints = { CheckpointSaid{ 1, 2, 0 } };	// not past node 2's state
		who[4].checkpoints = { CheckpointSaid{ 1, 2, 3 } };	// past the last stage's step
		for (int n : { 1, 3, 5, 7 })
			who[n].checkpoints = { CheckpointSaid{ 1, 2, 1, n != 5 } };	// written or not
		using List = std::vector<std::pair<int32_t, int>>;
		auto told = [&](int to) {
			List l;
			for (const auto *p : s.net.of(K_POLL)) {
				PollData pd;
				CHECK(unpack_poll(p->second.data, pd) && p->second.h.aux2 == 3);	// the last stage at 2
				if (p->first == to)
					l = pd.holders;
				else
					CHECK(pd.holders.empty());
			}
			return l;
		};
		s.period(2 * S, who);
		CHECK(told(2) == (List{ { 1, 1 }, { 1, 3 }, { 1, 5 }, { 1, 7 } }));
		CHECK(s.c.listed.count(2) && s.c.listed.at(2).holders.at(1) == (std::set<int>{ 1, 3, 5, 7 }));
		// node 2 answers: no usable state, and it pulls none: X(2, 1) is a dead end at those
		s.period(3 * S, who);
		CHECK(s.c.dead_ends.at({ 2, 1 }) == (std::set<int>{ 1, 3, 5, 7 }) && s.net.logged("at step 1 is at a dead end for node 2"));
		CHECK(told(2).empty() && s.c.counts.recomputations.empty());	// node 6 has a usable state
		// node 0 says it has X(2, 1): a holder it was not found at
		who[0].checkpoints.push_back(CheckpointSaid{ 1, 2, 1 });
		s.period(4 * S, who);
		CHECK(told(2) == (List{ { 1, 0 }, { 1, 1 }, { 1, 3 }, { 1, 5 }, { 1, 7 } }));
		// node 6 cannot go on from 0 either: R10 waits while the shard has a state to take, X(2, 1)
		who[6] = s.rec(6, false, make_attempt(1, -1), 0);
		who[2].requests[0].getting = who[6].requests[0].getting = true;	// they pull it
		s.period(5 * S, who);
		s.period(6 * S, who);
		CHECK(s.c.counts.recomputations.empty());
		// they found it at a dead end: the shard is broken, and recomputed
		who[2].requests[0].getting = who[6].requests[0].getting = false;
		s.period(7 * S, who);
		CHECK(s.c.counts.recomputations.size() == 1 && s.c.counts.recomputations[0].shards == std::vector<int>{ 2 });
	}
	{	// 8 holders a step, those that answered the latest poll first; the farthest step and the next lower; R10
		// without the list (holders_give off) does not count them
		for (bool on : { true, false }) {
			Scene s(3);	// 6 shards, 12 nodes: shard 2 has nodes 2 and 8; the last stage, shards 4 and 5
			s.lay.set.checkpoint_every = 8;
			s.lay.set.holders_give = on;
			auto who = s.all();
			for (int n : { 4, 5, 10, 11 })
				who[n] = s.rec(n, true, make_attempt(1, -1), 2);
			for (int n : { 2, 8 }) {	// they cannot go on from the empty state, and pull what they are told
				who[n] = s.rec(n, false, make_attempt(1, -1), -1);
				who[n].requests[0].getting = on;
			}
			for (int n : { 0, 1, 3, 4, 5, 6, 7, 9, 10, 11 })
				who[n].checkpoints = { CheckpointSaid{ 1, 2, 2 } };
			if (on)		// node 2 itself says it has one: not told it
				who[2].checkpoints = { CheckpointSaid{ 1, 2, 2 } };
			who[0].checkpoints.push_back(CheckpointSaid{ 1, 2, 1 });
			who[1].checkpoints.push_back(CheckpointSaid{ 1, 2, 0 });	// a third step: not told
			s.period(2 * S, who);
			auto quiet = who;
			quiet.erase(3);		// node 3 does not answer this poll
			s.period(3 * S, quiet);
			std::vector<std::pair<int32_t, int>> l;
			for (const auto *p : s.net.of(K_POLL)) {
				PollData pd;
				CHECK(unpack_poll(p->second.data, pd));
				if (p->first == 2)
					l = pd.holders;
			}
			if (on)
				CHECK(l == (std::vector<std::pair<int32_t, int>>{ { 2, 0 }, { 2, 1 }, { 2, 4 }, { 2, 5 }, { 2, 6 }, { 2, 7 },
										     { 2, 9 }, { 2, 10 }, { 1, 0 } }));
			else
				CHECK(l.empty());
			CHECK(s.c.counts.recomputations.size() == (on ? 0u : 1u));
		}
	}
}

// C6: what a node takes. Its own checkpoints and, in an attempt from -1, the empty state (empty_checkpoint); those
// its client told it holders of (holders_give) and the attempt's start or common checkpoint (by the directory's
// holders): the farthest from the attempt's start to C6's bound (the farther of the last stage's step, which the
// client's poll tells too, and the common checkpoint), only one farther than a state it has; a step found at a dead
// end gives way to the next. A state that cannot go on takes one too, in the middle of a step (stuck_takes). Its
// record says whether it pulls one (Said::getting) and which checkpoints its storage has written (said_written).
void test_checkpoint_sources()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.checkpoint_every = 2;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// home shard 0
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	uint64_t t = 2 * S;
	using List = std::vector<std::pair<int32_t, int>>;
	auto poll = [&](uint64_t attempt, int32_t common, int32_t last, const List &holders) {
		Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 8;
		m.h.step = 1;
		m.h.pos = m.h.aux = common;
		m.h.aux2 = (uint32_t)(last + 1);
		m.data = pack_poll(PollData{ {}, holders });
		n.message(++t, std::move(m));
	};
	auto said = [&]() { return n.record(true, 1).requests.at(0); };
	poll(make_attempt(1, -1), -1, -1, {});
	RequestState &c = n.requests.at(1);
	CHECK(c.state.held && c.state.done == -1);
	// the empty state, in an attempt from -1: its own; without empty_checkpoint, nothing
	n.lost(++t, n.load_epoch, 1, c.state.version);
	CHECK(n.best_source(c).step == -1 && n.best_source(c).own && said().usable && !said().getting);
	lay.set.empty_checkpoint = false;
	CHECK(n.best_source(c).step == NO_STATE && !said().usable);
	lay.set.empty_checkpoint = true;
	// an attempt from 4: the client tells holders of X(0, 8) (nodes 5, 6) and X(0, 6) (node 1), the last stage at 9
	poll(make_attempt(2, 4), 4, 9, { { 8, 5 }, { 8, 6 }, { 6, 1 } });
	CHECK(c.heard.top == 9 && c.checkpoints.told.at(8) == (std::vector<int>{ 5, 6 }));
	CHECK(n.best_source(c).step == 8 && !n.best_source(c).own && n.fetching(c) && said().usable && said().getting);
	const std::vector<int> h8 = n.checkpoint_holders(c, Name{ V_CHECKPOINT, 0, 0, 8 });	// pulled from them too
	CHECK(std::count(h8.begin(), h8.end(), 5) == 1 && std::count(h8.begin(), h8.end(), 6) == 1);
	lay.set.holders_give = false;	// without the list: the attempt's start, by the directory's holders
	CHECK(n.best_source(c).step == 4);
	lay.set.holders_give = true;
	// a step found at a dead end gives way to the next farthest: X(0, 6), then the start, then nothing
	c.checkpoints.dead[8] = { 5, 6 };
	CHECK(n.best_source(c).step == 6);
	c.checkpoints.dead[6] = { 1 };
	CHECK(n.best_source(c).step == 4);
	c.checkpoints.dead[4] = { 0, 3, 7 };
	CHECK(n.best_source(c).step == NO_STATE && !n.fetching(c) && !said().usable && !said().getting);
	// one of its own, kept: said written once its storage has written it (said_written); taken (its own first)
	n.keep_checkpoint(1, 0, 6, { 1, 2 });
	CHECK(n.record(true, 1).checkpoints == (std::vector<CheckpointSaid>{ { 1, 0, 6, false } }));
	n.checkpoint_written(++t, 1, 0, 6);
	CHECK(n.record(true, 1).checkpoints == (std::vector<CheckpointSaid>{ { 1, 0, 6, true } }));
	lay.set.said_written = false;
	n.keep_checkpoint(1, 0, 8, { 1, 2 });
	CHECK(n.record(true, 1).checkpoints == (std::vector<CheckpointSaid>{ { 1, 0, 6 }, { 1, 0, 8 } }));
	lay.set.said_written = true;
	CHECK(n.best_source(c).step == 8 && n.best_source(c).own && said().usable && !said().getting);
	// a state at 6 that cannot go on, in the middle of a step: its own X(0, 8) (stuck_takes), said usable as one it
	// reads itself; its own at 6 is not farther; without stuck_takes nothing while it computes
	c.state.held = true;
	c.state.done = 6;
	c.wait.stuck = true;
	c.computing.on = true;
	CHECK(n.best_source(c).step == 8 && n.best_source(c).own && said().usable && !said().getting);
	lay.set.stuck_takes = false;
	CHECK(n.best_source(c).step == NO_STATE);
	lay.set.stuck_takes = true;
	c.state.done = 8;	// past every checkpoint it can get: nothing
	CHECK(n.best_source(c).step == NO_STATE && !said().getting);
	n.keep_checkpoint(1, 0, 10, { 1, 2 });	// its own past the bound (the last stage at 9): not taken
	CHECK(n.best_source(c).step == NO_STATE && !said().getting);
	c.checkpoints.told[9] = { 5 };	// one told farther on, within the bound: pulled; its state said not usable
	CHECK(n.best_source(c).step == 9 && n.fetching(c) && !said().usable && said().getting);
	c.checkpoints.told.erase(9);
	c.computing.on = c.wait.stuck = false;
	// a new attempt: the list, the dead steps and the client's bound go
	poll(make_attempt(3, 4), 4, -1, {});
	CHECK(c.checkpoints.told.empty() && c.checkpoints.dead.empty() && c.heard.top == 4);
	CHECK(!io.logged("WRONG"));
}

// D2, C4: a node keeps every checkpoint it is sent, of any shard, and none goes when it leaves a shard
// (holders_give). Without it, only while the shard's nodes would pull it from it: on the shard or storing it; moved
// off a shard it does not store, it drops that shard's checkpoints; off one it stores, it keeps them.
void test_checkpoints_leave()
{
	for (bool give : { false, true }) {
		Layout lay = layout_of(2, 2, 8, 2, 0);
		lay.set.checkpoint_every = 2;
		lay.set.guard = false;
		lay.set.holders_give = give;
		lay.set.said_written = false;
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
		CHECK(n.shard == 3 && has(2, 6) == give && has(1, 2) && has(0, 4) && io.drops == (give ? 0 : 1) &&
		      io.flash.size() == (give ? 3u : 2u));
		checkpoint(6 * S, 6, 2, 8);	// shard 2's: neither on it nor storing it, it keeps it only as any holder
		CHECK(has(2, 8) == give && io.flash.size() == (give ? 4u : 2u));
		// a client's poll is answered with the checkpoints it keeps
		Msg pm = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		pm.h.attempt = make_attempt(1, -1);
		pm.h.src = 8;
		pm.h.step = 1;
		pm.h.pos = pm.h.aux = -1;
		io.out.clear();
		n.message(7 * S, std::move(pm));
		Record rec;
		std::vector<Name> names;
		CHECK(io.out.size() == 1 && unpack_record(io.out[0].second.data, rec, names));
		std::vector<CheckpointSaid> said = { { 1, 0, 4 }, { 1, 1, 2 } };
		if (give)
			said.insert(said.end(), { { 1, 2, 6 }, { 1, 2, 8 } });
		CHECK(rec.shard == 3 && rec.checkpoints == said);
		n.message(8 * S, assign_msg(0, n.record_version, 8, {}));	// back home: off shard 3, which it does not store
		n.loaded(8 * S + 1, n.load_epoch, true);
		CHECK(n.shard == 0 && has(1, 2) && has(0, 4) && has(2, 6) == give && io.drops == (give ? 0 : 1));
		CHECK(!io.logged("WRONG"));
	}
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
		m.h.pos = m.h.aux = common;
		n.message(t, std::move(m));
	};
	const uint64_t r1 = make_attempt(1, -1), r2 = make_attempt(2, -1);
	poll(2 * S, r1, 4);
	CHECK(n.requests.at(1).checkpoints.common == 4 && n.requests.at(1).checkpoints.below == 4);
	poll(3 * S, r2, -1);
	const RequestState &c = n.requests.at(1);
	CHECK(c.attempt == r2 && c.checkpoints.common == -1 && c.checkpoints.below == -1 && c.state.held && c.state.done == -1);
	checkpoint(4 * S, 1, 2, r2);
	CHECK(n.checkpoints.at(1).count({ 1, 2 }));
	poll(5 * S, r1, 4);		// late, of attempt 1
	CHECK(c.checkpoints.common == -1 && n.checkpoints.at(1).count({ 1, 2 }));
	poll(6 * S, r2, 2);
	CHECK(c.checkpoints.common == 2 && n.checkpoints.at(1).count({ 1, 2 }));
}

// Checkpoints, a node, by the layout's givers alone (without holders_give; the client's level below the common
// checkpoint it tells; each said as written): it keeps the checkpoints of the shards it stores; tells them in answer
// to a poll; drops those older than the common checkpoint it hears; starts an attempt from its own checkpoint; pulls
// one it has not (its record says usable meanwhile); finds a dead end when every node there that can hold it says
// it has not
void test_checkpoints_node()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.checkpoint_every = 2;
	lay.set.holders_give = lay.set.said_written = false;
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
		m.h.pos = m.h.aux = common;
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
	// read; while it is read nobody is told it is not here: each is told it is on its way (NAME_COMING), as of a
	// value (it may not have heard of this node, which is not near it: it is not gone)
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
	auto coming = [&](int to) {	// its record, saying the checkpoint is on its way
		int k = 0;
		for (const auto &[x, m] : io.out) {
			Record r;
			std::vector<Name> v;
			k += x == to && m.h.type == K_RECORD && why_of(m) == REC_NO && unpack_record(m.data, r, v) && v.size() == 1 &&
			     v[0].kind == (V_CHECKPOINT | NAME_COMING);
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
	io.give_reads(n, 4 * S + MS);	// sent when its link up is free, as it reckons (the answers before are off it)
	int through = 0;
	for (const auto &[x, m] : io.out) {
		Msg inner;
		through += x == 2 && m.h.type == K_RELAY && m.h.pos == 3 && unpack_inner(m.data, inner) && inner.h.type == K_CHECKPOINT &&
			   inner.h.step == 4;
	}
	CHECK(io.out.size() == 3 && sent(5) == 1 && sent(6) == 1 && sent(3) == 0 && through == 1 &&
	      n.counts.checkpoints_answered == given + 3 && n.reading.empty() && n.later.empty());
	// D3: a checkpoint given is not read and sent again to the same node while it is on its way (until it has left
	// this node's link up, as it reckons), nor said not to be here; once it has, it is, as a value is
	io.out.clear();
	pull_checkpoint(4 * S + MS + 1, 5);
	CHECK(io.reads.empty() && io.out.size() == 1 && coming(5) == 1);
	io.out.clear();
	// its bytes still here (given lately): sent at once, not read; the second when the first has left its link up
	pull_checkpoint(4 * S + 2 * MS, 5);
	pull_checkpoint(4 * S + 2 * MS, 7);
	CHECK(io.reads.empty() && sent(5) == 1 && sent(7) == 0 && coming(5) == 1 && coming(7) == 1 && n.later.size() == 1 &&
	      !io.wakes.empty() && io.wakes.back() > 4 * S + 2 * MS && n.counts.checkpoints_answered == given + 5);
	for (int i = 0; i < 3 && !n.later.empty(); i++)	// the records said meanwhile go ahead of it: woken again
		n.link_free(io.wakes.back());
	CHECK(sent(7) == 1 && n.later.empty());
	n.tick(4 * S + 3 * MS + lay.ns(lay.set.wait_in_ms));	// their bytes go once wait_in_ms has gone by: read again
	io.out.clear();
	pull_checkpoint(4 * S + 3 * MS + lay.ns(lay.set.wait_in_ms), 6);
	CHECK(io.reads.size() == 1 && coming(6) == 1 && sent(6) == 0);
	io.give_reads(n, 4 * S + 4 * MS + lay.ns(lay.set.wait_in_ms));
	CHECK(sent(6) == 1 && n.counts.checkpoints_answered == given + 6);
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
	std::map<int, std::vector<uint64_t>> pulled;
	for (uint64_t t = 6 * S; t < 7 * S; t += n.tick_ns()) {
		io.out.clear();
		n.tick(t);
		for (const auto &[to, m] : io.out)
			if (m.h.type == K_PULL && unpack_names(m.data, names) && names == std::vector<Name>{ Name{ V_CHECKPOINT, 0, 0, 6 } })
				pulled[to].push_back(t);
	}
	// of the givers (0, 3, 7: the nodes that store shard 0) those there, 3 and 7 (0 not heard for 4 s): the first by
	// ask_order alone after the wait (wait_in_ms), once more when its answer is overdue (quiet_ms: none came from it
	// before), and the next only when that one is overdue too (twice as long)
	const uint64_t q = lay.ns(lay.set.quiet_ms), w0 = 6 * S + lay.ns(lay.set.wait_in_ms);
	CHECK(pulled.size() == 2 && pulled[3].size() >= 2 && pulled[3][0] == w0 && pulled[3][1] >= w0 + q && pulled[3][1] < w0 + q + n.tick_ns() &&
	      pulled[7][0] >= pulled[3][1] + 2 * q && pulled[7][0] < pulled[3][1] + 2 * q + n.tick_ns());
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
	bool dead = false;	// C6: the step is dead; with no other to take, its record says no usable state (C5)
	for (uint64_t t = 8 * S; t < 12 * S && !dead; t += n.tick_ns()) {
		n.tick(t);
		if (!n.requests.at(1).wait.no.empty() || t > 9 * S) {
			r0.counter++;
			no.data = pack_record(r0, { Name{ V_CHECKPOINT, 0, 0, 8 } });
			n.message(t, Msg(no));
		}
		dead = c.checkpoints.dead.count(8) != 0;
	}
	CHECK(dead && !c.wait.stuck && !n.said_usable(c) && !n.fetching(c) && io.logged("at step 8 is at a dead end"));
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
	n.checkpoints[1][{ 0, 7 }] = NodeProtocol::HeldCheckpoint{ 12 * S, true };
	const int drops = io.drops;
	io.out.clear();
	pull_checkpoint(12 * S + 2, 5, 7, make_attempt(4, 8));
	CHECK(io.reads.size() == 1 && io.out.size() == 1 && coming(5) == 1);
	io.out.clear();
	io.give_reads(n, 12 * S + 3);
	CHECK(io.out.empty() && !n.checkpoints.at(1).count({ 0, 7 }) && io.drops == drops + 1 && !io.flash.count({ 1, 0, 7 }) &&
	      io.logged("its checkpoint of shard 0 at step 7 cannot be read whole"));
	// A dead end waits for the answers to settle. An attempt from step 10: node 0's "no" comes long after the node
	// pulled from everyone (as after a cut); node 3, not heard of before, answers a moment later that the
	// checkpoint is on its way from it (NAME_COMING): no dead end while it is there. Heard no more, it is gone and
	// the dead end comes.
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
		early = early || c.checkpoints.dead.count(10);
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
		rec3.data = pack_record(r3, { Name{ (uint8_t)(V_CHECKPOINT | NAME_COMING), 0, 0, 10 } });
		n.message(t, Msg(rec3));
		n.tick(t);
		early = early || c.checkpoints.dead.count(10);
	}
	CHECK(!early && n.there(3) && n.said_usable(c));
	dead = false;
	for (uint64_t t = t0 + 3 * S; t < t0 + 3 * S + lay.ns(lay.set.gone_ms) + 2 * S && !dead; t += n.tick_ns()) {
		no0(t);
		n.tick(t);
		dead = c.checkpoints.dead.count(10) != 0;
	}
	CHECK(dead && !n.there(3) && !n.said_usable(c));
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
	bool dead = false;
	for (; t < 7 * S && !dead; t += n.tick_ns()) {
		n.tick(t);
		if (t % S < n.tick_ns())	// their records go on, as each period
			for (int x : { 0, 3, 7 })
				tell(t, x, x == 0 ? 0 : 3);
		dead = c.checkpoints.dead.count(6) != 0;
	}
	CHECK(dead && c.checkpoints.dead.at(6) == (std::set<int>{ 0, 3, 7 }) && !n.fetching(c) && io.logged("a dead end"));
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
		m.h.pos = m.h.aux = common;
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
	poll(make_attempt(2, -1), 4);	// the common checkpoint of this attempt and the level below: step 4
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
// common checkpoint is 8. Shard 2's nodes cannot go on from step 10 from 5 s (past every checkpoint of shard 2: C6 has
// nothing to take): the start would be step 8 with node 3 there and the empty state without it (one level: told 8),
// so the recomputation waits for node 3, gone at 6 s, and starts from the empty state. Off: from step 8 at 5 s, which
// nobody but node 3 holds.
void test_quiet_giver()
{
	for (bool on : { true, false }) {
		Scene s;
		s.lay.set.checkpoint_every = 8;
		s.lay.set.quiet_waits = on;
		s.lay.set.two_levels = false;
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
		who[2] = s.rec(2, false, make_attempt(1, -1), 10);
		who[6] = s.rec(6, false, make_attempt(1, -1), 10);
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

// A checkpoint goes in pieces as a value does (pieces.h), behind everything else its node sends (D3): the pusher's
// pieces wait while its link up is busy, as it reckons, and go a millisecond of them at a time once it is free, the
// node asking to be woken then (Net::wake_at); a message sent meanwhile goes at once. Pulled while they wait, it says
// the checkpoint is on its way and for how long, and does not read it. A node that stores the shard puts the pieces
// together under the checkpoint's name, of one node's copy (another node's pieces are not taken), and pulls what is
// missing by piece from that node alone: the pieces known lost at once, the rest once its link is quiet. The giver,
// its pieces gone, reads it again and sends the pieces wanted.
void test_checkpoint_pieces()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	lay.set.checkpoint_every = 2;
	FakeIo io;
	NodeProtocol n(lay, 4, io);	// shard 0 (stage 0); the storers of shard 0 off it: 3 and 7
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.load_epoch, true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	Record r0;
	r0.shard = 0;
	r0.ready = true;
	r0.version = 1u << 20;
	n.message(2 * S, record_msg(r0, 0));	// node 0 is on shard 0: no storer off it
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
	RequestState &c = n.requests.at(1);
	const uint64_t t = 2 * S + 1;
	Done d;
	d.hidden = { 1 };
	n.done(t, n.load_epoch, 1, c.state.version, 0, std::move(d));	// step 0: a checkpoint step
	CHECK(io.snapshots == 1 && c.checkpoints.taking == 0);
	io.out.clear();
	n.up_free = t + 5 * MS;		// its link up busy, as it reckons, for 5 ms more
	n.snapshot_ready(t, n.load_epoch, 1, c.state.version, c.state.n_past, std::vector<char>(30000, 7));
	auto pieces = [&](int to) {	// the checkpoint's pieces sent to node `to`, by index
		std::vector<int> v;
		for (const auto &[x, m] : io.out)
			if (x == to && m.h.type == K_CHECKPOINT && m.h.to == 0 && m.h.step == 0 && m.h.part)
				v.push_back((int)(m.h.part & 0xffff));
		return v;
	};
	const size_t count = n.later.size() / 2;	// each storer's pieces
	CHECK(io.flash.count({ 1, 0, 0 }) && count == pieces_in(io.flash.at({ 1, 0, 0 }).size(), lay.set.datagram_max) && count > 20 &&
	      n.later.size() == 2 * count && pieces(3).empty() && pieces(7).empty() && io.wakes == std::vector<uint64_t>{ t + 5 * MS } &&
	      n.counts.checkpoints_pushed == 2);
	// pulled meanwhile (by node 3, to which they go): on its way, until its last piece to 3 has left: 5 ms, and its
	// pieces behind those before them
	const Name x0{ V_CHECKPOINT, 0, 0, 0 };
	{
		Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 3;
		m.data = pack_names({ x0 });
		n.message(t + 1, std::move(m));
	}
	Record r;
	std::vector<Name> names;
	const size_t last = io.flash.at({ 1, 0, 0 }).size() - (count - 1) * lay.set.datagram_max;
	const uint64_t until = t + 5 * MS + (count - 1) * n.link_ns(lay.set.datagram_max) + n.link_ns(last);
	CHECK(io.reads.empty() && io.out.size() == 1 && io.out[0].first == 3 && why_of(io.out[0].second) == REC_NO &&
	      unpack_record(io.out[0].second.data, r, names) && names == (std::vector<Name>{ Name{ (uint8_t)(V_CHECKPOINT | NAME_COMING), 0, 0, 0 } }) &&
	      io.out[0].second.h.aux == (int32_t)((until - t - 1) / MS + 1));
	n.tell(REC_PERIODIC, { 5 });	// what it sends meanwhile goes at once, ahead of the pieces
	CHECK(io.out.size() == 2 && io.out[1].first == 5 && io.out[1].second.h.type == K_RECORD && pieces(3).empty());
	const uint64_t free1 = n.up_free;
	n.link_free(free1);		// the link free: a millisecond of the pieces, to 3 first
	const std::vector<int> first = pieces(3);
	CHECK(!first.empty() && first.size() < count && first[0] == 0 && pieces(7).empty() &&
	      n.up_free - free1 <= MS + n.link_ns(lay.set.datagram_max) && io.wakes.back() == n.up_free);
	for (int i = 0; i < 100 && !n.later.empty(); i++)
		n.link_free(n.up_free);
	const std::vector<int> all3 = pieces(3), all7 = pieces(7);
	CHECK(n.later.empty() && all3.size() == count && all7.size() == count);
	for (size_t i = 0; i < count; i++)
		CHECK(all3[i] == (int)i && all7[i] == (int)i);
	// node 3 stores shard 0: it puts the pieces together
	FakeIo io3;
	NodeProtocol s(lay, 3, io3);
	s.start(1 * S, 1, lay.stores[3]);
	s.loaded(1 * S + 1, s.load_epoch, true);
	std::vector<Msg> to3;
	for (const auto &[x, m] : io.out)
		if (x == 3 && m.h.type == K_CHECKPOINT)
			to3.push_back(m);
	Msg pull3;			// its last pull of x0 to node 4
	auto pulled = [&](std::vector<int> &from) {	// the pieces of x0 it pulled since the last look, and from whom
		std::vector<int> want;
		from.clear();
		for (const auto &[x, m] : io3.out) {
			std::vector<Want> ws;
			if (m.h.type == K_PULL && unpack_wants(m.data, ws))
				for (const Want &w : ws)
					if (w.name == x0) {
						from.push_back(x);
						pull3 = m;
						for (int i = 0; i < w.count; i++)
							if (w.how == WANT_THESE && w.wants(i))
								want.push_back(i);
					}
		}
		io3.out.clear();
		return want;
	};
	uint64_t t3 = 3 * S;
	for (size_t i = 0; i + 2 < count; i++)	// piece 5 lost on the way, the last two not here yet
		if (i != 5)
			s.message(t3 += 1000, Msg(to3[i]));
	std::vector<int> from;
	CHECK(s.requests.at(1).kept.coming.count(x0) && pulled(from) == std::vector<int>{ 5 } && from == std::vector<int>{ 4 });
	Msg other = to3[count - 2];	// the same piece of node 0's copy: not taken
	other.h.src = 0;
	s.message(t3 += 1000, std::move(other));
	CHECK(s.requests.at(1).kept.coming.at(x0).missing == 3 && s.counts.pieces_wrong == 1);
	t3 += lay.ns(lay.set.quiet_ms) + MS;	// the link quiet: the rest too, from node 4 alone
	s.tick(t3);
	CHECK(pulled(from) == (std::vector<int>{ 5, (int)count - 2, (int)count - 1 }) && from == std::vector<int>{ 4 });
	// node 4, its pieces gone a moment ago: their bytes are still here (for such pulls); it sends the pieces wanted,
	// reading nothing, and says they are on their way
	io.out.clear();
	n.message(t3, Msg(pull3));
	CHECK(io.reads.empty() && io.out.size() == 4 && why_of(io.out[3].second) == REC_NO &&
	      pieces(3) == (std::vector<int>{ 5, (int)count - 2, (int)count - 1 }) && n.counts.repaired == 3);
	for (const auto &[x, m] : io.out)
		if (x == 3 && m.h.type == K_CHECKPOINT)
			s.message(t3 + 2 * MS, Msg(m));
	CHECK(!s.requests.at(1).kept.coming.count(x0) && s.checkpoints.at(1).count({ 0, 0 }) && io3.flash.at({ 1, 0, 0 }) == io.flash.at({ 1, 0, 0 }));
	// Another node storing shard 0, the same pieces lost; node 4 slow to answer its pulls (its answers behind what
	// crosses the network before them): what came is kept. Unanswered, it pulls again after wait_in_ms, not each
	// quiet_ms; what came goes once node 4, there (heard from: here a piece it has, again), has neither answered
	// a pull nor sent a piece missing for gone_ms
	{
		FakeIo io3b;
		NodeProtocol s2(lay, 3, io3b);
		s2.start(1 * S, 1, lay.stores[3]);
		s2.loaded(1 * S + 1, s2.load_epoch, true);
		uint64_t t = 3 * S;
		for (size_t i = 0; i + 2 < count; i++)
			if (i != 5)
				s2.message(t += 1000, Msg(to3[i]));
		auto pulls = [&] {
			int k = 0;
			for (const auto &[x, m] : io3b.out) {
				std::vector<Want> ws;
				k += x == 4 && m.h.type == K_PULL && unpack_wants(m.data, ws) && !ws.empty() && ws[0].name == x0;
			}
			io3b.out.clear();
			return k;
		};
		CHECK(pulls() == 1);	// piece 5, lost
		const uint64_t quiet = lay.ns(lay.set.quiet_ms), wait = lay.ns(lay.set.wait_in_ms), gone = lay.ns(lay.set.gone_ms);
		for (const uint64_t end = t + quiet + 10 * MS; t < end; t += s2.tick_ns())
			s2.tick(t);
		CHECK(pulls() == 1 && s2.requests.at(1).wait.from.count(x0));	// the link quiet: the rest (pieces came since)
		const uint64_t t1 = s2.requests.at(1).wait.from.at(x0).t;
		auto heard = [&](uint64_t t) {	// node 4 there
			if ((t - t1) % (100 * MS) < s2.tick_ns())
				s2.message(t, Msg(to3[0]));
		};
		int early = 0, again = 0;
		bool kept = true;
		for (t = t1 + MS; t < t1 + gone - MS; t += s2.tick_ns()) {
			heard(t);
			s2.tick(t);
			(t < t1 + wait ? early : again) += pulls();
			kept = kept && s2.requests.at(1).kept.coming.count(x0);
		}
		CHECK(early == 0 && again == (int)(gone / wait) - 1 && kept && s2.there(4));
		for (; t < t1 + gone + wait && s2.requests.at(1).kept.coming.count(x0); t += s2.tick_ns()) {
			heard(t);
			s2.tick(t);
		}
		CHECK(!s2.requests.at(1).kept.coming.count(x0) && t > t1 + gone && t <= t1 + gone + 2 * s2.tick_ns() && s2.there(4));
	}
	// One it takes no more, no piece of it coming since (here: it came to hold that checkpoint another way): what came
	// of it goes, nothing more of it is pulled
	{
		FakeIo io3c;
		NodeProtocol s3(lay, 3, io3c);
		s3.start(1 * S, 1, lay.stores[3]);
		s3.loaded(1 * S + 1, s3.load_epoch, true);
		uint64_t t = 3 * S;
		for (size_t i = 0; i + 2 < count; i++)
			if (i != 5)
				s3.message(t += 1000, Msg(to3[i]));
		CHECK(s3.requests.at(1).kept.coming.count(x0) && s3.keeps_checkpoint(s3.requests.at(1), 0, 0));
		s3.keep_checkpoint(1, 0, 0, io.flash.at({ 1, 0, 0 }));
		io3c.out.clear();
		s3.tick(t += lay.ns(lay.set.quiet_ms) + MS);
		int pulls = 0;
		for (const auto &[x, m] : io3c.out)
			pulls += m.h.type == K_PULL;
		CHECK(!s3.keeps_checkpoint(s3.requests.at(1), 0, 0) && !s3.requests.at(1).kept.coming.count(x0) && pulls == 0);
	}
	CHECK(!io.logged("WRONG") && !io3.logged("WRONG"));
}
