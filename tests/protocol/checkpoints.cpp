// The protocol's tests (main.cpp): checkpoints, the client's side and the node's.
#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

// The client's common checkpoint, told in its poll with the level below; a recomputation from it (The start), or from
// the empty state when it is older than the greatest level below told (without keep_level_below: the greatest told)
void test_checkpoints_client()
{
	{
		Scene s;
		s.set.checkpoint_every = 8;
		auto who = s.all();
		for (int n = 0; n < 4; n++) {	// every shard's checkpoint at step 0; at step 8 shards 0, 1, 2 only
			who[n].checkpoints = { CheckpointEntry{ 1, n, 0 } };
			if (n < 3)
				who[n].checkpoints.push_back(CheckpointEntry{ 1, n, 8 });
		}
		who[5].checkpoints = { CheckpointEntry{ 2, 3, 8 } };	// another request's
		s.period(2 * S, who);
		CHECK(s.c.common().common() == 0);
		s.period(3 * S, who);
		CHECK(!s.net.of(K_POLL).empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == 0);
		who[7].checkpoints = { CheckpointEntry{ 1, 3, 8 } };	// shard 3's on its other node does as well
		s.period(4 * S, who);
		CHECK(s.c.common().common() == 8 && s.c.common().below() == 0 && s.c.counts().recomputations.empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == 8 && p->second.h.aux == 0);
		// shard 2's nodes cannot go on from step 10, past every checkpoint of shard 2 (Get: nothing to take)
		who[2] = s.rec(2, false, make_attempt(1, -1), 10);
		who[2].checkpoints = { CheckpointEntry{ 1, 2, 0 }, CheckpointEntry{ 1, 2, 8 } };
		who[6] = s.rec(6, false, make_attempt(1, -1), 10);
		s.period(5 * S, who);
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.attempt() == make_attempt(2, 8) && s.net.logged("attempt 2 from step 8"));
		CHECK(s.c.common().common() == 8 && s.c.common().below() == 8);
	}
	// the common checkpoint rises 0, 8, 16; shard 3's checkpoints at 8 and 16 are no longer heard of. Two levels:
	// the nodes keep what is not older than the level below told, 8: a recomputation starts from 8, or, with
	// shard 3's at step 0 only, from the empty state. One level: they keep 16 only, and it starts from the empty
	// state
	for (int k = 0; k < 3; k++) {
		Scene s;
		s.set.checkpoint_every = 8;
		s.set.keep_level_below = k < 2;
		auto who = s.all();
		for (int st : { 0, 8, 16 }) {
			for (int n = 0; n < 4; n++)
				who[n].checkpoints.push_back(CheckpointEntry{ 1, n, st });
			s.period((2 + st / 8) * S, who);
			CHECK(s.c.common().common() == st);
		}
		CHECK(s.c.common().below() == 8 && s.c.polls().told_below() == 8 && s.c.polls().told() == 16);
		who[3].checkpoints = { CheckpointEntry{ 1, 3, 0 } };
		if (k == 0)
			who[3].checkpoints.push_back(CheckpointEntry{ 1, 3, 8 });
		for (int n : { 2, 6 }) {	// stuck past every checkpoint of shard 2
			who[n] = s.rec(n, false, make_attempt(1, -1), 20);
			who[n].checkpoints = { CheckpointEntry{ 1, 2, 0 }, CheckpointEntry{ 1, 2, 8 } };
		}
		s.period(5 * S, who);
		const int32_t from = k == 0 ? 8 : -1;
		// the common checkpoint belongs to an attempt: the new one's is its start, and so is the level below
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.attempt() == make_attempt(2, from) && s.c.common().common() == from &&
		      s.c.common().below() == from);
		s.period(6 * S, who);
		CHECK(!s.net.of(K_POLL).empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == from && p->second.h.aux == from && p->second.h.attempt == make_attempt(2, from));
	}
	{	// a checkpoint its storage has not written yet does not make the common checkpoint
		Scene s;
		s.set.checkpoint_every = 8;
		auto who = s.all();
		for (int n = 0; n < 4; n++)
			who[n].checkpoints = { CheckpointEntry{ 1, n, 0 }, CheckpointEntry{ 1, n, 8, n != 1 } };
		s.period(2 * S, who);
		CHECK(s.c.common().common() == 0);
	}
	{	// another client's attempt, followed: its common checkpoint is that attempt's start, and so is the one
		// told in the polls; one told above it would have the nodes drop the checkpoint the attempt starts from
		Scene s;
		s.set.checkpoint_every = 8;
		auto who = s.all();
		for (int n = 0; n < 4; n++)
			who[n].checkpoints = { CheckpointEntry{ 1, n, 0 }, CheckpointEntry{ 1, n, 8 } };
		s.period(2 * S, who);
		CHECK(s.c.common().common() == 8 && s.c.polls().told() == 8);
		s.period(3 * S, s.all(make_attempt(2, 0)));
		CHECK(s.c.attempt() == make_attempt(2, 0) && s.c.common().common() == 0 && s.c.polls().told() == 8 && s.c.counts().recomputations.empty());
		CHECK(!s.net.of(K_POLL).empty());
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == 0 && p->second.h.aux == 0 && p->second.h.attempt == make_attempt(2, 0));
		// one from a step beyond the greatest told: told in the polls, it is the greatest told
		s.period(4 * S, s.all(make_attempt(3, 16)));
		CHECK(s.c.attempt() == make_attempt(3, 16) && s.c.common().common() == 16 && s.c.polls().told() == 16);
		for (const auto *p : s.net.of(K_POLL))
			CHECK(p->second.h.pos == 16 && p->second.h.aux == 16);
	}
	// The holders: a checkpoint counts on any node that holds it (any_holder). Without it, only on a node the shard's
	// nodes pull it from: on the shard, or storing it (nodes n stores shards n mod 4 and n + 1 mod 4). Node 5 is
	// on shard 1 and stores 1 and 2: shard 3's checkpoint it says it has (it was on shard 3 and left) is not
	// counted; on shard 3 it is; so is node 6's, which stores shard 3 from shard 2
	for (int k = 0; k < 6; k++) {
		Scene s;
		s.set.checkpoint_every = 8;
		s.set.any_holder = k >= 3;
		auto who = s.all();
		for (int n = 0; n < 4; n++) {
			who[n].checkpoints = { CheckpointEntry{ 1, n, 0 } };
			if (n < 3)
				who[n].checkpoints.push_back(CheckpointEntry{ 1, n, 8 });
		}
		const int by = k % 3 == 2 ? 6 : 5;
		who[by].checkpoints = { CheckpointEntry{ 1, 3, 8 } };
		if (k % 3 == 1)
			who[5].shard = 3;
		s.period(2 * S, who);
		CHECK(s.c.common().common() == (k == 0 ? 0 : 8));
	}
	{	// no checkpoints in the settings: none counted
		Scene s;
		auto who = s.all();
		for (int n = 0; n < 4; n++)
			who[n].checkpoints = { CheckpointEntry{ 1, n, 8 } };
		s.period(2 * S, who);
		CHECK(s.c.common().common() == -1);
	}
}

// The start (RememberedDeadEnds::starts): an attempt that started from a checkpoint and found it at a dead end on a shard (a ready
// node of the shard of this attempt without a state, and not saying its state usable: it could not get the checkpoint:
// Get) does not start from it again until a holder not counted then says it has the shard's checkpoint (were it not
// remembered, the same holders would make the same common checkpoint, and the next attempt would start from it
// again). The client's count alone (give false): without the holders it tells (any_holder), which have the
// shard's nodes say the dead end themselves (test_holders_told). With them from attempt 2 on (give true), the
// shard's nodes find the holders told at a dead end, and the holders it remembers for the start are those it
// counts, node 0 off the layout too
void test_dead_start()
{
	for (bool give : { false, true }) {
		Scene s;
		s.set.checkpoint_every = 8;
		s.set.any_holder = false;
		auto with_checkpoints = [&](std::map<int, NodeRecord> who) {
			for (int n = 0; n < 4; n++)
				who[n].checkpoints = { CheckpointEntry{ 1, n, 0 }, CheckpointEntry{ 1, n, 8 } };
			if (give)
				who[0].checkpoints.push_back(CheckpointEntry{ 1, 2, 8 });
			return who;
		};
		auto who = s.all();
		who[2] = s.rec(2, false);
		who[6] = s.rec(6, false);
		s.period(2 * S, with_checkpoints(who));
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.attempt() == make_attempt(2, 8) && s.c.common().common() == 8);
		// attempt 2: shard 2's nodes have no state and could not get X(2, 8)
		s.set.any_holder = give;
		const uint64_t a2 = make_attempt(2, 8);
		who = s.all(a2);
		who[2] = s.rec(2, false, a2, NO_STATE);
		who[6] = s.rec(6, false, a2, NO_STATE);
		uint64_t t = 3;
		if (give) {	// told the holders of X(2, 8) in this poll, they say in the next that they pull none
			s.period(t++ * S, with_checkpoints(who));
			CHECK(s.c.counts().recomputations.size() == 1 && s.c.dead_ends().listed().count(2) && s.c.dead_ends().listed().count(6));
		}
		s.period(t++ * S, with_checkpoints(who));
		CHECK(s.c.counts().recomputations.size() == 2 && s.net.logged("is at a dead end on shard 2"));
		CHECK(s.c.attempt() == make_attempt(3, -1));
		CHECK(s.c.dead_ends().starts().size() == 1 && s.c.dead_ends().starts().at(8).at(2) == (give ? std::set<int>{ 0, 2 } : std::set<int>{ 2 }));
		// the same holders: step 8 is not the common checkpoint of attempt 3
		const uint64_t a3 = make_attempt(3, -1);
		s.period(t++ * S, with_checkpoints(s.all(a3)));
		CHECK(s.c.common().common() == -1);
		// node 6 (on shard 2) says it has X(2, 8): a holder not counted then
		who = with_checkpoints(s.all(a3));
		who[6].checkpoints = { CheckpointEntry{ 1, 2, 8 } };
		s.period(t * S, who);
		CHECK(s.c.common().common() == 8 && s.c.counts().recomputations.size() == 2);
	}
	// an attempt that started from the empty state, or whose common checkpoint has risen above its start (its nodes
	// may be taking either): nothing is remembered. Without the empty state as a checkpoint: with it, a node without
	// a state in an attempt from -1 takes it, and the shard is not broken
	for (int k = 0; k < 2; k++) {
		Scene s;
		s.set.checkpoint_every = 8;
		s.set.any_holder = s.set.empty_checkpoint = false;
		const uint64_t a = k == 0 ? make_attempt(1, -1) : make_attempt(2, 0);
		auto who = s.all(a);
		for (int n = 0; n < 4; n++)
			who[n].checkpoints = { CheckpointEntry{ 1, n, 0 }, CheckpointEntry{ 1, n, 8 } };
		s.period(2 * S, who);	// following attempt 2 (k 1): its common checkpoint is its start, 0
		who[2] = s.rec(2, false, a, NO_STATE);
		who[2].checkpoints = { CheckpointEntry{ 1, 2, 0 }, CheckpointEntry{ 1, 2, 8 } };
		who[6] = s.rec(6, false, a, NO_STATE);
		s.period(3 * S, who);	// k 1: the common checkpoint rises to 8 first
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.dead_ends().starts().empty() && !s.net.logged("dead end"));
	}
}

// any_holder: to a node without a usable state the client tells, in its poll, the holders of its shard's checkpoints
// from past the node's state to Get's bound (the farthest held by another node and the next lower, 8 each, those that
// answered its latest poll first, written or not), and the last stage's step it knows (aux2). Recompute counts the
// state such a node would take. The start (RememberedDeadEnds::found): a node told holders that says no usable state
// and not that it pulls one has found them at a dead end: remembered until a holder not among them says it has it.
void test_holders_told()
{
	{
		Scene s;
		s.set.checkpoint_every = 8;
		auto who = s.all();
		for (int n : { 3, 7 })	// the last stage's shard 3 is at step 2 (the request's steps: 0 to 3)
			who[n] = s.rec(n, true, make_attempt(1, -1), 2);
		who[2] = s.rec(2, false, make_attempt(1, -1), 0);	// shard 2: node 2 cannot go on from 0, node 6 can
		who[6] = s.rec(6, true, make_attempt(1, -1), 2);
		who[0].checkpoints = { CheckpointEntry{ 1, 2, 0 } };	// not past node 2's state
		who[4].checkpoints = { CheckpointEntry{ 1, 2, 3 } };	// past the last stage's step
		for (int n : { 1, 3, 5, 7 })
			who[n].checkpoints = { CheckpointEntry{ 1, 2, 1, n != 5 } };	// written or not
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
		CHECK(s.c.dead_ends().listed().count(2) && s.c.dead_ends().listed().at(2).holders.at(1) == (std::set<int>{ 1, 3, 5, 7 }));
		// node 2 answers: no usable state, and it pulls none: X(2, 1) is a dead end at those
		s.period(3 * S, who);
		CHECK(s.c.dead_ends().found().at({ 2, 1 }) == (std::set<int>{ 1, 3, 5, 7 }) && s.net.logged("at step 1 is at a dead end for node 2"));
		CHECK(told(2).empty() && s.c.counts().recomputations.empty());	// node 6 has a usable state
		// node 0 says it has X(2, 1): a holder it was not found at
		who[0].checkpoints.push_back(CheckpointEntry{ 1, 2, 1 });
		s.period(4 * S, who);
		CHECK(told(2) == (List{ { 1, 0 }, { 1, 1 }, { 1, 3 }, { 1, 5 }, { 1, 7 } }));
		// node 6 cannot go on from 0 either: Recompute waits while the shard has a state to take, X(2, 1)
		who[6] = s.rec(6, false, make_attempt(1, -1), 0);
		who[2].requests[0].getting = who[6].requests[0].getting = true;	// they pull it
		s.period(5 * S, who);
		s.period(6 * S, who);
		CHECK(s.c.counts().recomputations.empty());
		// they found it at a dead end: the shard is broken, and recomputed
		who[2].requests[0].getting = who[6].requests[0].getting = false;
		s.period(7 * S, who);
		CHECK(s.c.counts().recomputations.size() == 1 && s.c.counts().recomputations[0].shards == std::vector<int>{ 2 });
	}
	{	// 8 holders a step, those that answered the latest poll first; the farthest step and the next lower; Recompute
		// without the list (any_holder off) does not count them
		for (bool on : { true, false }) {
			Scene s(3);	// 6 shards, 12 nodes: shard 2 has nodes 2 and 8; the last stage, shards 4 and 5
			s.set.checkpoint_every = 8;
			s.set.any_holder = on;
			auto who = s.all();
			for (int n : { 4, 5, 10, 11 })
				who[n] = s.rec(n, true, make_attempt(1, -1), 2);
			for (int n : { 2, 8 }) {	// they cannot go on from the empty state, and pull what they are told
				who[n] = s.rec(n, false, make_attempt(1, -1), -1);
				who[n].requests[0].getting = on;
			}
			for (int n : { 0, 1, 3, 4, 5, 6, 7, 9, 10, 11 })
				who[n].checkpoints = { CheckpointEntry{ 1, 2, 2 } };
			if (on)		// node 2 itself says it has one: not told it
				who[2].checkpoints = { CheckpointEntry{ 1, 2, 2 } };
			who[0].checkpoints.push_back(CheckpointEntry{ 1, 2, 1 });
			who[1].checkpoints.push_back(CheckpointEntry{ 1, 2, 0 });	// a third step: not told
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
			CHECK(s.c.counts().recomputations.size() == (on ? 0u : 1u));
		}
	}
}

// Get: what a node takes. Its own checkpoints and, in an attempt from -1, the empty state (empty_checkpoint); those its
// client told it holders of (any_holder) and the attempt's start or common checkpoint (by the directory's holders):
// the farthest from the attempt's start to Get's bound (the farther of the last stage's step, which the client's poll
// tells too, and the common checkpoint), only one farther than a state it has; a step found at a dead end gives way to
// the next. A state that cannot go on takes one too, in the middle of a step (stuck_recovers). Its record says whether it
// pulls one (RequestStatus::getting) and which checkpoints its storage has written.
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
	using List = std::vector<std::pair<int32_t, int>>;
	auto poll = [&](uint64_t attempt, int32_t common, int32_t last, const List &holders) {
		Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 8;
		m.h.step = 1;
		m.h.pos = m.h.aux = common;
		m.h.aux2 = (uint32_t)(last + 1);
		m.data = pack_poll(PollData{ -1, 0, {}, {}, holders });
		n.message(++t, std::move(m));
	};
	auto said = [&]() { return n.membership().record(true, 1).requests.at(0); };
	poll(make_attempt(1, -1), -1, -1, {});
	NodeRequest &c = ProtocolTest::requests(n).at(1);
	CHECK(c.state.held() && c.state.done() == -1);
	// the empty state, in an attempt from -1: its own; without empty_checkpoint, nothing
	n.lost(++t, n.membership().load_epoch(), 1, c.state.version());
	CHECK(n.membership().best_source(c).step == -1 && n.membership().best_source(c).own && said().usable && !said().getting);
	set.empty_checkpoint = false;
	CHECK(n.membership().best_source(c).step == NO_STATE && !said().usable);
	set.empty_checkpoint = true;
	// an attempt from 4: the client tells holders of X(0, 8) (nodes 5, 6) and X(0, 6) (node 1), the last stage at 9
	poll(make_attempt(2, 4), 4, 9, { { 8, 5 }, { 8, 6 }, { 6, 1 } });
	CHECK(c.peers.top_told() == 9 && c.recovery.told().at(8) == (std::vector<int>{ 5, 6 }));
	CHECK(n.membership().best_source(c).step == 8 && !n.membership().best_source(c).own && n.membership().fetching(c) && said().usable && said().getting);
	const std::vector<int> h8 = c.recovery.holders(ValueName{ V_CHECKPOINT, 0, 0, 8 }, n.membership().facts());	// pulled from them too
	CHECK(std::count(h8.begin(), h8.end(), 5) == 1 && std::count(h8.begin(), h8.end(), 6) == 1);
	set.any_holder = false;	// without the list: the attempt's start, by the directory's holders
	CHECK(n.membership().best_source(c).step == 4);
	set.any_holder = true;
	// a step found at a dead end gives way to the next farthest: X(0, 6), then the start, then nothing
	dead_found(c.recovery, 8, { 5, 6 });
	CHECK(n.membership().best_source(c).step == 6);
	dead_found(c.recovery, 6, { 1 });
	CHECK(n.membership().best_source(c).step == 4);
	dead_found(c.recovery, 4, { 0, 3, 7 });
	CHECK(n.membership().best_source(c).step == NO_STATE && !n.membership().fetching(c) && !said().usable && !said().getting);
	// one of its own, kept: said written once its storage has written it; taken (its own first), written or not
	ProtocolTest::checkpoints(n).keep(1, 0, 6, { 1, 2 });
	CHECK(n.membership().record(true, 1).checkpoints == (std::vector<CheckpointEntry>{ { 1, 0, 6, false } }));
	n.checkpoint_written(++t, 1, 0, 6);
	CHECK(n.membership().record(true, 1).checkpoints == (std::vector<CheckpointEntry>{ { 1, 0, 6, true } }));
	ProtocolTest::checkpoints(n).keep(1, 0, 8, { 1, 2 });
	CHECK(n.membership().record(true, 1).checkpoints == (std::vector<CheckpointEntry>{ { 1, 0, 6, true }, { 1, 0, 8, false } }));
	CHECK(n.membership().best_source(c).step == 8 && n.membership().best_source(c).own && said().usable && !said().getting);
	// a state at 6 that cannot go on, in the middle of a step: its own X(0, 8) (stuck_recovers), said usable as one it
	// reads itself; its own at 6 is not farther; without stuck_recovers nothing while it computes
	ProtocolTest::held(c.state) = true;
	ProtocolTest::done(c.state) = 6;
	ProtocolTest::stuck(c.wait) = true;
	ProtocolTest::on(c.computing) = true;
	CHECK(n.membership().best_source(c).step == 8 && n.membership().best_source(c).own && said().usable && !said().getting);
	set.stuck_recovers = false;
	CHECK(n.membership().best_source(c).step == NO_STATE);
	set.stuck_recovers = true;
	ProtocolTest::done(c.state) = 8;	// past every checkpoint it can get: nothing
	CHECK(n.membership().best_source(c).step == NO_STATE && !said().getting);
	ProtocolTest::checkpoints(n).keep(1, 0, 10, { 1, 2 });	// its own past the bound (the last stage at 9): not taken
	CHECK(n.membership().best_source(c).step == NO_STATE && !said().getting);
	c.recovery.holders_told({ { 8, 5 }, { 8, 6 }, { 6, 1 }, { 9, 5 } }, lay.N);	// one told farther on, within the bound:
	// pulled; its state said not usable
	CHECK(n.membership().best_source(c).step == 9 && n.membership().fetching(c) && !said().usable && said().getting);
	c.recovery.holders_told({ { 8, 5 }, { 8, 6 }, { 6, 1 } }, lay.N);
	ProtocolTest::on(c.computing) = ProtocolTest::stuck(c.wait) = false;
	// a new attempt: the list, the dead steps and the client's bound go
	poll(make_attempt(3, 4), 4, -1, {});
	CHECK(c.recovery.told().empty() && c.recovery.dead().empty() && c.peers.top_told() == 4);
	CHECK(!io.logged("WRONG"));
}

// The kept line (kept_from): every step from it up to the last stage's step is one whose values the nodes that made
// them still keep (KeptValues::keep_of), the step before it is not. Get takes no state behind it: of a step before the
// one before it, by the last stage's step the node heard; the empty state neither. A new attempt brings the line back
// to its start.
void test_kept_line()
{
	for (int ck : { 1, 4, 16 })
		for (int sk : { 1, 4, 16 })
			for (int32_t M = 1; M <= 12; M++)
				for (int32_t top = -1; top <= 40; top++) {
					Settings s;
					s.chunks_kept = ck;
					s.steps_kept = sk;
					const int32_t line = kept_from(top, M, ck, sk);
					auto kept = [&](int32_t i) { return i > top - KeptValues::keep_of(i, 1, M, s); };
					for (int32_t i = std::max(line, 0); i <= top; i++)
						CHECK(kept(i));
					CHECK(line <= top);
					if (line >= 1)
						CHECK(!kept(line - 1));
				}
	// the prompt's steps not known: by the longer of the two
	CHECK(kept_from(18, 1, 16, 16) == 3 && kept_from(-1, 4, 16, 16) == -16 && kept_from(20, -1, 4, 16) == 5 &&
	      kept_from(20, -1, 16, 4) == 5);

	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	set.chunks_kept = set.steps_kept = 4;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// home shard 0
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	uint64_t t = 2 * S;
	using List = std::vector<std::pair<int32_t, int>>;
	auto poll = [&](uint64_t attempt, int32_t last, const List &holders) {
		Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = 8;
		m.h.step = 1;
		m.h.pos = m.h.aux = -1;
		m.h.aux2 = (uint32_t)(last + 1);
		m.data = pack_poll(PollData{ -1, 0, {}, {}, holders });
		n.message(++t, std::move(m));
	};
	auto said = [&]() { return n.membership().record(true, 1).requests.at(0); };
	poll(make_attempt(1, -1), -1, {});
	NodeRequest &c = ProtocolTest::requests(n).at(1);
	n.lost(++t, n.membership().load_epoch(), 1, c.state.version());
	CHECK(n.membership().best_source(c).step == -1);
	// the last stage at 9: the line at 6 (values kept 4 steps), no state of a step before 5. The client tells
	// holders of X(0, 6) and X(0, 4): the first is pulled
	poll(make_attempt(1, -1), 9, { { 6, 5 }, { 4, 6 } });
	CHECK(c.top() == 9 && c.kept_line(set) == 6 && said().top == 9);	// its record says what it knows (item 137)
	CHECK(n.membership().best_source(c).step == 6 && !n.membership().best_source(c).own && said().getting);
	// (PeerProgress::top, item 137: what a record of the last stage said stays in its attempt once the record is
	// forgotten, and goes when another attempt begins, which starts at its start)
	{
		PeerProgress p;
		const uint64_t a1 = make_attempt(1, -1), a2 = make_attempt(2, 3);
		p.attempt_begins(a1);
		PeerStatus x;
		x.attempt = a1;
		x.last_stage = true;
		x.done = 7;
		p.record_in(4, x);
		x.done = 5;
		p.record_in(9, x);
		CHECK(p.top(a1) == 7);
		p.forget(4);
		CHECK(p.top(a1) == 7 && !p.of(4));
		p.attempt_begins(a2);
		CHECK(p.top(a2) == 3);
		x.attempt = a2;
		x.done = 4;
		p.record_in(9, x);
		CHECK(p.top(a2) == 4);
	}
	// its own X(0, 5), just at the line, once X(0, 6) is at a dead end; X(0, 4) behind it, nor the empty state
	ProtocolTest::checkpoints(n).keep(1, 0, 5, { 1, 2 });
	ProtocolTest::checkpoints(n).keep(1, 0, 4, { 1, 2 });
	dead_found(c.recovery, 6, { 5 });
	CHECK(n.membership().best_source(c).step == 5 && n.membership().best_source(c).own && said().usable);
	ProtocolTest::checkpoints(n).forget(1, 0, 5);
	CHECK(n.membership().best_source(c).step == NO_STATE && !n.membership().fetching(c) && !said().usable && !said().getting);
	set.steps_kept = 16;	// kept longer: X(0, 4) goes on, and the empty state too, X(0, 4) the farther
	CHECK(c.kept_line(set) == -6 && n.membership().best_source(c).step == 4 && n.membership().best_source(c).own);
	set.steps_kept = 4;
	// a new attempt from -1: the last stage at its start, the empty state taken
	poll(make_attempt(2, -1), -1, {});
	CHECK(c.state.held() && c.state.done() == -1 && c.kept_line(set) <= 0);
	CHECK(!io.logged("WRONG"));
}

// Get, between two steps: a node with a usable state whose own checkpoint farther on comes within the bound while it
// computes takes it at the end of that step. It computes nothing more until it has read it, and takes it when read; one
// that cannot be read is forgotten, and the node goes on from the state it has.
void test_own_farther_at_step_end()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Snapshot sv;	// X(0, 4): a prompt of one token, the tokens of steps 0 .. 4
	sv.M = 1;
	sv.last = 7;
	sv.n_past = 5;
	for (int32_t i = 0; i <= 4; i++)
		sv.tokens.push_back({ i, 70 + i });
	sv.blob = std::vector<char>(8, 4);
	io.flash[{ 1, 0, 4 }] = pack_snapshot(sv);
	Node n(lay, default_link, set, 4, io, io);	// shard 0: stage 0
	n.start(1 * S, 1, lay.stores[4], { StoredCheckpoint{ 1, 0, 4, 1 * S } });
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	q.tokens = { 70, 71, 72, 73, 74 };
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
	NodeRequest &c = ProtocolTest::requests(n).at(1);
	uint64_t t = 2 * S;
	auto done = [&](int32_t step) {
		StepResult d;
		d.hidden = { 1 };
		n.done(++t, n.membership().load_epoch(), 1, c.state.version(), step, std::move(d));
	};
	CHECK(c.computing.on() && c.computing.step() == 0 && io.reads.empty());	// X(0, 4) past the bound
	c.peers.heard_top(4);	// the last stage at 4 meanwhile
	done(0);	// read, nothing computed meanwhile
	CHECK(!c.computing.on() && c.state.done() == 0 && io.reads.size() == 1 && n.membership().said_usable(c));
	n.tick(++t);
	CHECK(!c.computing.on() && io.reads.size() == 1);
	io.give_reads(n, ++t);
	CHECK(c.state.done() == 4 && io.restores == 1 && c.computing.on() && c.computing.step() == 5);
	CHECK(io.logged("request 1: starts from its own checkpoint at step 4"));
	// one that cannot be read: forgotten, and the node goes on (step 6's input, the token of step 5, here)
	ProtocolTest::checkpoints(n).keep(1, 0, 6, { 1, 2 });
	c.peers.heard_top(6);
	Msg y = make_msg((uint16_t)K_VALUE, 1, 0, 0, 0);
	set_name(y.h, ValueName{ V_TOKEN, 0, 0, 5 });
	y.h.attempt = c.attempt;
	y.h.src = 6;
	y.data.resize(4);
	const int32_t tok = 75;
	memcpy(y.data.data(), &tok, 4);
	n.message(++t, std::move(y));
	done(5);
	CHECK(!c.computing.on() && io.reads.size() == 1);
	io.give_reads(n, ++t);
	CHECK(!n.checkpoints().holds(1, 0, 6) && c.state.done() == 5 && c.computing.on() && c.computing.step() == 6 && io.restores == 1);
	CHECK(io.logged("its checkpoint of shard 0 at step 6 cannot be read whole"));
	CHECK(!io.logged("WRONG"));
}

// The holders, Drop: a node keeps every checkpoint it is sent, of any shard, and none goes when it leaves a shard
// (any_holder). Without it, only while the shard's nodes would pull it from it: on the shard or storing it; moved
// off a shard it does not store, it drops that shard's checkpoints; off one it stores, it keeps them.
void test_checkpoints_leave()
{
	for (bool give : { false, true }) {
		Layout lay = ring_layout(2, 2, 8, 2, 0);
		Settings set = settings_for_tests();
		set.checkpoint_every = 2;
		set.assign_guard = false;
		set.any_holder = give;
		FakeIo io;
		Node n(lay, default_link, set, 4, io, io);	// home shard 0; it stores shards 0 and 1
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.membership().load_epoch(), true);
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
		auto has = [&](int q, int32_t step) { return n.checkpoints().holds(1, q, step); };
		checkpoint(2 * S, 1, 1, 2);	// it stores shard 1
		checkpoint(2 * S, 0, 0, 4);	// its shard
		CHECK(has(1, 2) && has(0, 4) && io.flash.size() == 2);
		n.message(3 * S, assign_msg(2, n.membership().version(), 8, {}));	// to shard 2, which it does not store by the layout
		n.loaded(3 * S + 1, n.membership().load_epoch(), true);
		n.stored(3 * S + 2, 2);		// its storage holds shard 2 now, fetched: no node pulls shard 2's checkpoints from it
		CHECK(n.membership().shard() == 2 && has(1, 2) && has(0, 4) && io.drops == 0);	// it stores shards 0 and 1 still
		checkpoint(4 * S, 6, 2, 6);	// its shard's, now
		CHECK(has(2, 6) && io.flash.size() == 3);
		n.message(5 * S, assign_msg(3, n.membership().version(), 8, {}));	// to shard 3: off shard 2, which it does not store
		n.loaded(5 * S + 1, n.membership().load_epoch(), true);
		CHECK(n.membership().shard() == 3 && has(2, 6) == give && has(1, 2) && has(0, 4) && io.drops == (give ? 0 : 1) &&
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
		NodeRecord rec;
		std::vector<ValueName> names;
		CHECK(io.out.size() == 1 && unpack_record(io.out[0].second.data, rec, names));
		std::vector<CheckpointEntry> said = { { 1, 0, 4, false }, { 1, 1, 2, false } };	// none written yet
		if (give)
			said.insert(said.end(), { { 1, 2, 6, false }, { 1, 2, 8, false } });
		CHECK(rec.shard == 3 && rec.checkpoints == said);
		n.message(8 * S, assign_msg(0, n.membership().version(), 8, {}));	// back home: off shard 3, which it does not store
		n.loaded(8 * S + 1, n.membership().load_epoch(), true);
		CHECK(n.membership().shard() == 0 && has(1, 2) && has(0, 4) && has(2, 6) == give && io.drops == (give ? 0 : 1));
		CHECK(!io.logged("WRONG"));
	}
}

// The common checkpoint: a node's belongs to an attempt: a new attempt's is its start; a late poll of an older attempt
// neither raises it nor drops a checkpoint
void test_common_attempt()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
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
	CHECK(n.requests().at(1).common.common() == 4 && n.requests().at(1).common.below() == 4);
	poll(3 * S, r2, -1);
	const NodeRequest &c = n.requests().at(1);
	CHECK(c.attempt == r2 && c.common.common() == -1 && c.common.below() == -1 && c.state.held() && c.state.done() == -1);
	checkpoint(4 * S, 1, 2, r2);
	CHECK(n.checkpoints().holds(1, 1, 2));
	poll(5 * S, r1, 4);		// late, of attempt 1
	CHECK(c.common.common() == -1 && n.checkpoints().holds(1, 1, 2));
	poll(6 * S, r2, 2);
	CHECK(c.common.common() == 2 && n.checkpoints().holds(1, 1, 2));
}

// Checkpoints, a node, by the layout's givers alone (without any_holder; the client's level below the common
// checkpoint it tells; none written yet by its storage): it keeps the checkpoints of the shards it stores; tells them in answer
// to a poll; drops those older than the common checkpoint it hears; starts an attempt from its own checkpoint; pulls
// one it has not (its record says usable meanwhile); finds a dead end when every node there that can hold it says
// it has not
void test_checkpoints_node()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	set.any_holder = false;
	set.pushers = 0;	// none of its checkpoints pushed (Take and keep): what it sends here is what it is asked
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// home shard 0; it stores shards 0 and 1
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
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
	CHECK(n.checkpoints().holds(1, 1, 2) && n.checkpoints().holds(1, 0, 4) && !n.checkpoints().holds(1, 2, 2) && io.flash.size() == 3);
	poll(3 * S, r1, -1);	// a client's poll is answered with the checkpoints of its request
	NodeRecord rec;
	std::vector<ValueName> names;
	CHECK(io.out.size() == 1 && unpack_record(io.out[0].second.data, rec, names));
	CHECK(rec.checkpoints == (std::vector<CheckpointEntry>{ { 1, 0, 4, false }, { 1, 1, 2, false } }) && rec.requests.size() == 2);
	poll(3 * S, r1, -1, 2);
	CHECK(io.out.size() == 1 && unpack_record(io.out[0].second.data, rec, names));
	CHECK(rec.checkpoints == (std::vector<CheckpointEntry>{ { 2, 0, 3, false } }));
	poll(4 * S, r1, 4);		// the common checkpoint: step 4
	CHECK(n.checkpoints().of(1)->size() == 1 && io.drops == 1 && n.requests().at(1).common.common() == 4);
	checkpoint(4 * S, 1, 1, 2, r1);	// older than the common checkpoint: not kept
	CHECK(n.checkpoints().of(1)->size() == 1);
	// On its way: a checkpoint pulled is read from the storage once for the nodes that pull it meanwhile, sent to each
	// when read; while it is read nobody is told it is not here: each is told it is on its way (NAME_COMING), as of a
	// value (it may not have heard of this node, which is not near it: it is not gone)
	const uint64_t given = n.counts().checkpoints_answered;
	auto pull_checkpoint = [&](uint64_t t, int from, int32_t step = 4, uint64_t attempt = make_attempt(1, -1)) {
		Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		m.h.attempt = attempt;
		m.h.src = from;
		m.data = pack_names({ ValueName{ V_CHECKPOINT, 0, 0, step } });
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
			NodeRecord r;
			std::vector<ValueName> v;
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
		m.data = pack_names({ ValueName{ V_CHECKPOINT, 0, 0, 4 } });
		Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
		w.h.src = 2;
		w.h.pos = 4;
		w.data = pack_inner(m);
		n.message(4 * S + 1, std::move(w));
	}
	CHECK(io.reads.size() == 1 && io.out.size() == 4);
	io.out.clear();
	io.give_reads(n, 4 * S + MS);	// sent when its link up is free, as it reckons (the answers before are off it)
	int through = 0;
	for (const auto &[x, m] : io.out) {
		Msg inner;
		through += x == 2 && m.h.type == K_RELAY && m.h.pos == 3 && unpack_inner(m.data, inner) && inner.h.type == K_CHECKPOINT &&
			   inner.h.step == 4;
	}
	CHECK(io.out.size() == 3 && sent(5) == 1 && sent(6) == 1 && sent(3) == 0 && through == 1 &&
	      n.counts().checkpoints_answered == given + 3 && n.checkpoints().reading().empty() && n.transport().up.queued().empty());
	// On its way: a checkpoint given is not read and sent again to the same node while it is on its way (until it has
	// left this node's link up, as it reckons), nor said not to be here; once it has, it is, as a value is
	io.out.clear();
	pull_checkpoint(4 * S + MS + 1, 5);
	CHECK(io.reads.empty() && io.out.size() == 1 && coming(5) == 1);
	io.out.clear();
	// its bytes still here (given lately): sent at once, not read; the second when the first has left its link up
	pull_checkpoint(4 * S + 2 * MS, 5);
	pull_checkpoint(4 * S + 2 * MS, 7);
	CHECK(io.reads.empty() && sent(5) == 1 && sent(7) == 0 && coming(5) == 1 && coming(7) == 1 && n.transport().up.queued().size() == 1 &&
	      !io.wakes.empty() && io.wakes.back() > 4 * S + 2 * MS && n.counts().checkpoints_answered == given + 5);
	for (int i = 0; i < 3 && !n.transport().up.queued().empty(); i++)	// the records said meanwhile go ahead of it: woken again
		n.woken(io.wakes.back());
	CHECK(sent(7) == 1 && n.transport().up.queued().empty());
	n.tick(4 * S + 3 * MS + ms_ns(set.ask_after_ms));	// their bytes go once ask_after_ms has gone by: read again
	io.out.clear();
	pull_checkpoint(4 * S + 3 * MS + ms_ns(set.ask_after_ms), 6);
	CHECK(io.reads.size() == 1 && coming(6) == 1 && sent(6) == 0);
	io.give_reads(n, 4 * S + 4 * MS + ms_ns(set.ask_after_ms));
	CHECK(sent(6) == 1 && n.counts().checkpoints_answered == given + 6);
	// Get: in attempt 1 its state is the empty one and the common checkpoint 4: between two steps it took its own
	// checkpoint at step 4, read for node 6 above
	CHECK(n.requests().at(1).state.held() && n.requests().at(1).state.done() == 4 && io.restores == 1);
	// an attempt from step 4: its own checkpoint, read off the loop; usable meanwhile
	poll(5 * S, make_attempt(2, 4), 4);
	const NodeRequest &c = n.requests().at(1);
	CHECK(!c.state.held() && n.membership().said_usable(c) && io.reads.size() == 1 && io.restores == 1);
	bool pulls_it = false;				// it has it: it does not pull it from the others
	for (uint64_t t = 5 * S + 1; t < 6 * S; t += n.tick_ns()) {
		io.out.clear();
		n.tick(t);
		for (const auto &[to, m] : io.out)
			pulls_it = pulls_it || (m.h.type == K_PULL && unpack_names(m.data, names) && !names.empty() && names[0].kind == V_CHECKPOINT);
	}
	CHECK(io.reads.size() == 1 && !pulls_it);	// read once
	io.give_reads(n, 6 * S - 1);
	CHECK(c.state.held() && c.state.done() == 4 && c.state.n_past() == 24 && io.restores == 2 && c.kept.tokens().size() == 5 && c.kept.tokens().at(4).token == 104);
	CHECK(c.peers.top_told() == 4 && io.logged("starts from its own checkpoint at step 4"));
	// an attempt from step 6, which it has not: it pulls it, and its record says usable meanwhile
	poll(6 * S, make_attempt(3, 6), 4);
	CHECK(!c.state.held() && n.membership().fetching(c) && n.membership().said_usable(c));
	std::map<int, std::vector<uint64_t>> pulled;
	for (uint64_t t = 6 * S; t < 7 * S; t += n.tick_ns()) {
		io.out.clear();
		n.tick(t);
		for (const auto &[to, m] : io.out)
			if (m.h.type == K_PULL && unpack_names(m.data, names) && names == std::vector<ValueName>{ ValueName{ V_CHECKPOINT, 0, 0, 6 } })
				pulled[to].push_back(t);
	}
	// of the givers (0, 3, 7: the nodes that store shard 0) those there, 3 and 7 (0 not heard for 4 s): the first by
	// ask_order alone after the wait (ask_after_ms), once more when its answer is overdue (quiet_ms: none came from it
	// before), and the next only when that one is overdue too (twice as long)
	const uint64_t q = ms_ns(set.quiet_ms), w0 = 6 * S + ms_ns(set.ask_after_ms);
	CHECK(pulled.size() == 2 && pulled[3].size() >= 2 && pulled[3][0] == w0 && pulled[3][1] >= w0 + q && pulled[3][1] < w0 + q + n.tick_ns() &&
	      pulled[7][0] >= pulled[3][1] + 2 * q && pulled[7][0] < pulled[3][1] + 2 * q + n.tick_ns());
	checkpoint(7 * S, 0, 0, 6, make_attempt(3, 6));
	CHECK(c.state.held() && c.state.done() == 6 && io.restores == 3 && n.checkpoints().holds(1, 0, 6) && io.logged("starts from node 0's checkpoint at step 6"));
	// an attempt from step 8: node 0, the only one heard from, has not got it: a dead end
	poll(8 * S, make_attempt(4, 8), 4);
	CHECK(n.membership().said_usable(c) && !c.state.held());
	Msg no = make_msg((uint16_t)K_RECORD, 1, 0, 0, 0);
	no.h.flags = REC_NO;
	no.h.src = 0;
	NodeRecord r0;
	r0.shard = 0;
	r0.ready = true;
	r0.version = 1u << 20;
	r0.counter = 1;
	r0.requests = { RequestStatus{ 1, make_attempt(4, 8), NO_STATE, false } };
	bool dead = false;	// Get: the step is dead; with no other to take, its record says no usable state (The start)
	for (uint64_t t = 8 * S; t < 12 * S && !dead; t += n.tick_ns()) {
		n.tick(t);
		if (!ProtocolTest::missing(n.requests().at(1).wait).empty() || t > 9 * S) {
			r0.counter++;
			no.data = pack_record(r0, { ValueName{ V_CHECKPOINT, 0, 0, 8 } });
			n.message(t, Msg(no));
		}
		dead = c.recovery.dead().count(8) != 0;
	}
	CHECK(dead && !c.wait.stuck() && !n.membership().said_usable(c) && !n.membership().fetching(c) && io.logged("at step 8 is at a dead end"));
	// a checkpoint that cannot be read: forgotten, and nothing sent when that is found
	io.flash.erase({ 1, 0, 6 });
	io.out.clear();
	pull_checkpoint(12 * S, 5, 6, make_attempt(4, 8));
	CHECK(io.reads.size() == 1 && io.out.size() == 1 && coming(5) == 1);
	io.out.clear();
	io.give_reads(n, 12 * S + 1);
	CHECK(io.out.empty() && !n.checkpoints().holds(1, 0, 6) && io.logged("its checkpoint of shard 0 at step 6 cannot be read"));
	// one read but not whole (its tokens cut off): forgotten as one that cannot be read, here and in the storage
	io.flash[{ 1, 0, 7 }] = std::vector<char>(20, 0);
	io.flash[{ 1, 0, 7 }][12] = 9;	// 9 tokens, none there
	ProtocolTest::stored(ProtocolTest::checkpoints(n))[1][{ 0, 7 }] = StoredCheckpoints::HeldCheckpoint{ 12 * S, true };
	const int drops = io.drops;
	io.out.clear();
	pull_checkpoint(12 * S + 2, 5, 7, make_attempt(4, 8));
	CHECK(io.reads.size() == 1 && io.out.size() == 1 && coming(5) == 1);
	io.out.clear();
	io.give_reads(n, 12 * S + 3);
	CHECK(io.out.empty() && !n.checkpoints().holds(1, 0, 7) && io.drops == drops + 1 && !io.flash.count({ 1, 0, 7 }) &&
	      io.logged("its checkpoint of shard 0 at step 7 cannot be read whole"));
	// A dead end waits for the answers to settle. An attempt from step 10: node 0's "no" comes long after the node
	// pulled from everyone (as after a cut); node 3, not heard of before, answers a moment later that the
	// checkpoint is on its way from it (NAME_COMING): no dead end while it is there. Heard no more, it is gone and
	// the dead end comes.
	poll(13 * S, make_attempt(5, 10), 4);
	CHECK(!c.state.held() && n.membership().fetching(c) && n.membership().said_usable(c) && !n.contacts().there(3, n.clock().now()));
	const uint64_t t0 = 15 * S, half = ms_ns(set.ask_after_ms) / 2;
	for (uint64_t t = 13 * S; t < t0; t += n.tick_ns())
		n.tick(t);
	CHECK(!c.wait.stuck() && c.wait.wide_since() && c.wait.wide_since() + ms_ns(set.ask_after_ms) < t0 && !n.contacts().there(0, n.clock().now()));
	r0.requests = { RequestStatus{ 1, make_attempt(5, 10), NO_STATE, false } };
	auto no0 = [&](uint64_t t) {
		r0.counter++;
		no.data = pack_record(r0, { ValueName{ V_CHECKPOINT, 0, 0, 10 } });
		n.message(t, Msg(no));
	};
	no0(t0);
	bool early = false;
	for (uint64_t t = t0; t < t0 + half; t += n.tick_ns()) {
		n.tick(t);
		early = early || c.recovery.dead().count(10);
	}
	CHECK(!early && n.contacts().there(0, n.clock().now()) && n.membership().said_usable(c));	// the answers have not settled
	NodeRecord r3 = r0;
	r3.shard = 3;
	Msg rec3 = make_msg((uint16_t)K_RECORD, 1, 0, 0, 0);
	rec3.h.flags = REC_NO;
	rec3.h.src = 3;
	for (uint64_t t = t0 + half; t < t0 + 3 * S; t += n.tick_ns()) {	// each pull answered by both
		no0(t);
		r3.counter++;
		rec3.data = pack_record(r3, { ValueName{ (uint8_t)(V_CHECKPOINT | NAME_COMING), 0, 0, 10 } });
		n.message(t, Msg(rec3));
		n.tick(t);
		early = early || c.recovery.dead().count(10);
	}
	CHECK(!early && n.contacts().there(3, n.clock().now()) && n.membership().said_usable(c));
	dead = false;
	for (uint64_t t = t0 + 3 * S; t < t0 + 3 * S + ms_ns(set.gone_ms) + 2 * S && !dead; t += n.tick_ns()) {
		no0(t);
		n.tick(t);
		dead = c.recovery.dead().count(10) != 0;
	}
	CHECK(dead && !n.contacts().there(3, n.clock().now()) && !n.membership().said_usable(c));
}

// A state dropped while the snapshot for a checkpoint was being taken (here: a new attempt): that
// checkpoint is not taken when the node comes to the step again, in an attempt whose common
// checkpoint is beyond it (Take and keep)
// Get, and whom it is asked of: a checkpoint pulled is asked of one giver at a time, by ask_order: the one on the shard
// (it took it) first; one that says it has not it has the next asked at once; one that says nothing, one more at the
// next pull; every giver that said it has not: a dead end, as when all were asked at once. With no giver there, every
// giver is asked.
void test_checkpoint_asked()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// home shard 0; the givers of shard 0's: 0 on it, 3 and 7 that store it (on shard 3)
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	const uint64_t a = make_attempt(2, 6);	// an attempt from step 6, whose checkpoint node 4 has not
	Msg p = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
	p.h.attempt = a;
	p.h.src = 8;
	p.h.step = 1;
	p.h.pos = -1;
	n.message(2 * S, std::move(p));
	const NodeRequest &c = n.requests().at(1);
	CHECK(n.membership().fetching(c));
	uint64_t counter = 0;
	auto tell = [&](uint64_t t, int x, int32_t q, const std::vector<ValueName> &no = {}) {	// x's record (and its "no")
		NodeRecord r;
		r.shard = q;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, a, 6, true } };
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
	const ValueName x6{ V_CHECKPOINT, 0, 0, 6 };
	std::vector<ValueName> names;
	auto asked = [&]() {		// whom it asked for the checkpoint since the last look
		std::set<int> to;
		for (const auto &[x, m] : io.out)
			if (m.h.type == K_PULL && unpack_names(m.data, names) && names == std::vector<ValueName>{ x6 })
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
		dead = c.recovery.dead().count(6) != 0;
	}
	CHECK(dead && c.recovery.dead().at(6) == (std::set<int>{ 0, 3, 7 }) && !n.membership().fetching(c) && io.logged("a dead end"));
	// no giver there (none heard): every giver asked, as before
	FakeIo io2;
	Node n2(lay, default_link, set, 4, io2, io2);
	n2.start(1 * S, 1, lay.stores[4]);
	n2.loaded(1 * S + 1, n2.membership().load_epoch(), true);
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
			if (m.h.type == K_PULL && unpack_names(m.data, names) && names == std::vector<ValueName>{ x6 })
				all.insert(x);
		io2.out.clear();
	}
	CHECK(all == (std::set<int>{ 0, 3, 7 }));
}

// Get: a giver that said the checkpoint is on its way, whose pieces then stopped coming, is asked again at the next
// pull, and no other giver with it. Once nothing asked has come of it for gone_ms, what came of it goes, and with it
// whom the checkpoint was pulled from (review_pieces), but not what that giver said: it has it coming. Node 4 pulls
// shard 0's checkpoint at step 6 of node 0 first, as in test_checkpoint_asked; node 0 says it is on its way and sends
// its first piece alone, its records going on.
void test_checkpoint_asked_again()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	const uint64_t a = make_attempt(2, 6);
	Msg p = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
	p.h.attempt = a;
	p.h.src = 8;
	p.h.step = 1;
	p.h.pos = -1;
	n.message(2 * S, std::move(p));
	const NodeRequest &c = n.requests().at(1);
	CHECK(n.membership().fetching(c));
	uint64_t counter = 0;
	auto tell = [&](uint64_t t, int x, int32_t q, const std::vector<ValueName> &no = {}) {	// x's record (and its "no")
		NodeRecord r;
		r.shard = q;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, a, 6, true } };
		Msg m = make_msg((uint16_t)K_RECORD, no.empty() ? 0 : 1, 0, 0, 0);
		m.h.flags = no.empty() ? REC_PERIODIC : REC_NO;
		m.h.attempt = a;
		m.h.src = x;
		m.data = pack_record(r, no);
		n.message(t, std::move(m));
	};
	for (int x : { 0, 3, 7 })
		tell(2 * S + 1, x, x == 0 ? 0 : 3);
	const ValueName x6{ V_CHECKPOINT, 0, 0, 6 };
	std::vector<ValueName> names;
	auto asked = [&]() {		// whom it asked for the checkpoint since the last look
		std::set<int> to;
		for (const auto &[x, m] : io.out)
			if (m.h.type == K_PULL && unpack_names(m.data, names) && names == std::vector<ValueName>{ x6 })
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
	CHECK(first == (std::set<int>{ 0 }));
	tell(t, 0, 0, { ValueName{ (uint8_t)(V_CHECKPOINT | NAME_COMING), 0, 0, 6 } });
	Snapshot sv;
	sv.M = 1;
	sv.last = 7;
	sv.n_past = 26;
	sv.blob = std::vector<char>(6000, 6);
	Msg m = make_msg((uint16_t)K_CHECKPOINT, 1, 0, 0, 0);
	m.h.attempt = a;
	m.h.src = 0;
	m.h.to = 0;
	m.h.step = 6;
	m.data = pack_snapshot(sv);
	const std::vector<Msg> ps = pieces_of(std::move(m), default_link.datagram_max);
	n.message(t += MS, Msg(ps[0]));
	CHECK(ps.size() > 2 && c.incoming.has(x6));
	bool dropped = false;
	std::set<int> again;
	for (; t < 9 * S && again.empty(); t += n.tick_ns()) {
		n.tick(t);
		if (t % S < n.tick_ns())	// their records go on, as each period
			for (int x : { 0, 3, 7 })
				tell(t, x, x == 0 ? 0 : 3);
		dropped = dropped || !c.incoming.has(x6);
		const std::set<int> s = asked();
		if (dropped)
			again = s;
	}
	CHECK(dropped && again == (std::set<int>{ 0 }) && n.membership().fetching(c));
}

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
		m.h.step = 1;
		m.h.pos = m.h.aux = common;
		n.message(++t, std::move(m));
		n.tick(++t);
	};
	done(0);	// a checkpoint step: its snapshot, then the checkpoint
	CHECK(io.snapshots == 1 && c.checkpointing.taking() == 0);
	n.snapshot_ready(++t, n.membership().load_epoch(), 1, c.state.version(), c.state.n_past(), std::vector<char>(8, 0));
	CHECK(io.flash.count({ 1, 0, 0 }) && c.computing.on() && c.computing.step() == 1);
	done(1);
	done(2);	// the next checkpoint's snapshot is being taken ...
	CHECK(io.snapshots == 2 && c.snapshot.pending() && c.checkpointing.taking() == 2);
	poll(make_attempt(2, -1), -1);	// ... when another attempt, from the empty state, drops the state
	CHECK(c.attempt == make_attempt(2, -1) && !c.snapshot.pending() && c.computing.on() && c.computing.step() == 0);
	poll(make_attempt(2, -1), 4);	// the common checkpoint of this attempt and the level below: step 4
	CHECK(c.common.common() == 4 && io.flash.empty());
	done(0);
	done(1);
	done(2);	// older than the common checkpoint: no checkpoint
	CHECK(io.snapshots == 2 && !c.snapshot.pending() && c.computing.on() && c.computing.step() == 3);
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
	for (int32_t i = 0; i <= 6; i++)
		sv.tokens.push_back({ i, 100 + i });
	sv.blob = std::vector<char>(8, 6);
	io.flash[{ 1, 0, 6 }] = pack_snapshot(sv);
	Node n(lay, default_link, set, 4, io, io);
	n.start(1 * S, 2, lay.stores[4], { StoredCheckpoint{ 1, 0, 6, 1 * S } });
	CHECK(n.checkpoints().holds(1, 0, 6) && n.membership().incarnation() == 2 && n.membership().version() == (uint64_t)2 << 32);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Msg m = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
	m.h.attempt = make_attempt(3, 6);
	m.h.src = 8;
	m.h.step = 1;
	m.h.pos = 6;
	n.message(2 * S, std::move(m));
	const NodeRequest &c = n.requests().at(1);
	io.give_reads(n, 2 * S + 1);
	CHECK(c.state.held() && c.state.done() == 6 && c.state.n_past() == 26 && io.restores == 1 && c.kept.tokens().size() == 7 && c.kept.tokens().at(6).token == 106);
	CHECK(io.logged("request 1: starts from its own checkpoint at step 6"));
	NodeRecord rec;
	std::vector<ValueName> names;
	bool said = false;
	for (const auto &[x, o] : io.out)
		if (x == 8 && o.h.type == K_RECORD && why_of(o) == REC_POLL && unpack_record(o.data, rec, names))
			said = rec.checkpoints == (std::vector<CheckpointEntry>{ { 1, 0, 6 } });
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
	CHECK(!c.state.held() && io.reads.size() == 1);
	poll(3 * S + 1, make_attempt(5, -1), -1);
	CHECK(c.state.held() && c.state.done() == -1);
	io.give_reads(n, 3 * S + 2);
	CHECK(io.restores == 1 && c.state.held() && c.state.done() == -1 && n.checkpoints().reading().empty());
	// ... one without a state in the middle of an attempt, with its own checkpoint to start from, says its state is
	// usable while it is read, as it will once started from it
	NodeRequest &w = ProtocolTest::requests(n).at(1);
	w.peers.heard_top(6);			// the last stage is at step 6
	n.lost(4 * S, n.membership().load_epoch(), 1, w.state.version());
	CHECK(!w.state.held() && !n.membership().fetching(w) && n.membership().said_usable(w));
	n.tick(4 * S + 1);
	CHECK(io.reads.size() == 1 && n.membership().said_usable(w));
	io.give_reads(n, 4 * S + 2);
	CHECK(w.state.held() && w.state.done() == 6 && io.restores == 2);
}

// A quiet holder, The common checkpoint and The start: shard 3's checkpoints are on node 3 alone, which answers until 2
// s (heard at 1.5 s), when the common checkpoint is 8. Shard 2's nodes cannot go on from step 10 from 5 s (past every
// checkpoint of shard 2: Get has nothing to take): the start would be step 8 with node 3 there and the empty state
// without it (one level: told 8), so the recomputation waits for node 3, gone at 6 s, and starts from the empty state
// (not from step 8 at 5 s, which nobody but node 3 holds).
void test_quiet_giver()
{
	Scene s;
	s.set.checkpoint_every = 8;
	s.set.keep_level_below = false;
	auto with_checkpoints = [&](std::map<int, NodeRecord> who) {
		for (int n = 0; n < 4; n++)
			if (who.count(n))
				who[n].checkpoints = { CheckpointEntry{ 1, n, 0 }, CheckpointEntry{ 1, n, 8 } };
		return who;
	};
	auto who = s.all();
	s.period(2 * S, with_checkpoints(who));
	CHECK(s.c.common().common() == 8);
	who.erase(3);
	for (int t = 3; t <= 4; t++)
		s.period(t * S, with_checkpoints(who));
	who[2] = s.rec(2, false, make_attempt(1, -1), 10);
	who[6] = s.rec(6, false, make_attempt(1, -1), 10);
	s.period(5 * S, with_checkpoints(who));
	CHECK(s.c.counts().recomputations.empty() && s.c.common().common() == 8);
	s.period(6 * S, with_checkpoints(who));
	CHECK(s.c.counts().recomputations.size() == 1 && s.c.attempt() == make_attempt(2, -1));
}

// A checkpoint goes in pieces as a value does (pieces.h), behind everything else its node sends (On its way): unasked,
// the pusher's first pieces (a millisecond of its link) wait while its link up is busy, as it reckons, and go a
// millisecond of them at a time once it is free, the node asking to be woken then (NodeNetwork::wake_at); a message sent
// meanwhile goes at once. Pulled while they wait, it says the checkpoint is on its way and for how long, and does not
// read it. A node that stores the shard puts the pieces together under the checkpoint's name, of one node's copy
// (another node's pieces are not taken), and asks the rest of that node alone, at its own pace: never more asked and
// not come than its window, a piece known lost (one asked after it came) asked again first, those lost at the end
// once nothing came for quiet_ms and a trip. The giver sends the pieces asked from its bytes, reading nothing.
void test_checkpoint_pieces()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	set.checkpoint_every = 2;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// shard 0 (stage 0); the storers of shard 0 off it: 3 and 7
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	NodeRecord r0;
	r0.shard = 0;
	r0.ready = true;
	r0.version = 1u << 20;
	n.message(2 * S, record_msg(r0, 0));	// node 0 is on shard 0: no storer off it
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
	const NodeRequest &c = n.requests().at(1);
	const uint64_t t = 2 * S + 1;
	StepResult d;
	d.hidden = { 1 };
	n.done(t, n.membership().load_epoch(), 1, c.state.version(), 0, std::move(d));	// step 0: a checkpoint step
	CHECK(io.snapshots == 1 && c.checkpointing.taking() == 0);
	io.out.clear();
	ProtocolTest::transport(n).up.set_free_at(t + 5 * MS);		// its link up busy, as it reckons, for 5 ms more
	n.snapshot_ready(t, n.membership().load_epoch(), 1, c.state.version(), c.state.n_past(), std::vector<char>(60000, 7));
	auto pieces = [&](int to) {	// the checkpoint's pieces sent to node `to`, by index
		std::vector<int> v;
		for (const auto &[x, m] : io.out)
			if (x == to && m.h.type == K_CHECKPOINT && m.h.to == 0 && m.h.step == 0 && m.h.part)
				v.push_back((int)(m.h.part & 0xffff));
		return v;
	};
	const int b = n.link.burst_pieces();
	const int count = io.flash.count({ 1, 0, 0 }) ? (int)pieces_in(io.flash.at({ 1, 0, 0 }).size(), default_link.datagram_max) : 0;
	CHECK(b > 6 && count > 4 * b && n.transport().up.queued().size() == (size_t)b && pieces(3).empty() && pieces(7).empty() &&
	      io.wakes == std::vector<uint64_t>{ t + 5 * MS } && n.counts().checkpoints_pushed == 1);	// to node 3 first
	// pulled meanwhile (by node 3, to which they go): on its way, until its last piece to 3 has left: 5 ms, and its
	// pieces behind those before them
	const ValueName x0{ V_CHECKPOINT, 0, 0, 0 };
	{
		Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 3;
		m.data = pack_names({ x0 });
		n.message(t + 1, std::move(m));
	}
	NodeRecord r;
	std::vector<ValueName> names;
	const uint64_t until = t + 5 * MS + (uint64_t)b * n.link.ns(default_link.datagram_max);
	CHECK(io.reads.empty() && io.out.size() == 1 && io.out[0].first == 3 && why_of(io.out[0].second) == REC_NO &&
	      unpack_record(io.out[0].second.data, r, names) && names == (std::vector<ValueName>{ ValueName{ (uint8_t)(V_CHECKPOINT | NAME_COMING), 0, 0, 0 } }) &&
	      io.out[0].second.h.aux == (int32_t)((until - t - 1) / MS + 1));
	ProtocolTest::membership(n).tell(REC_PERIODIC, { 5 });	// what it sends meanwhile goes at once, ahead of the pieces
	CHECK(io.out.size() == 2 && io.out[1].first == 5 && io.out[1].second.h.type == K_RECORD && pieces(3).empty());
	const uint64_t free1 = n.transport().up.free_at();
	n.woken(free1);		// the link free: a millisecond of the pieces, to 3 first
	const std::vector<int> first = pieces(3);
	CHECK(!first.empty() && (int)first.size() <= b && first[0] == 0 && n.transport().up.free_at() - free1 <= MS + n.link.ns(default_link.datagram_max) &&
	      (n.transport().up.queued().empty() || io.wakes.back() == n.transport().up.free_at()));	// more waiting: woken once the link is free again
	for (int i = 0; i < 100 && !n.transport().up.queued().empty(); i++)
		n.woken(n.transport().up.free_at());
	const std::vector<int> all3 = pieces(3), all7 = pieces(7);
	CHECK(n.transport().up.queued().empty() && (int)all3.size() == b && (int)all7.size() == b);	// node 7's begun once node 3's had left
	for (int i = 0; i < b; i++)
		CHECK(all3[i] == i);
	// node 3 stores shard 0: it puts the pieces together, the rest asked of node 4
	std::vector<Msg> to3;
	for (const auto &[x, m] : io.out)
		if (x == 3 && m.h.type == K_CHECKPOINT)
			to3.push_back(m);
	auto storer = [&](FakeIo &o) {
		auto s = std::make_unique<Node>(lay, default_link, set, 3, o, o);
		s->start(1 * S, 1, lay.stores[3]);
		s->loaded(1 * S + 1, s->membership().load_epoch(), true);
		return s;
	};
	auto asks = [&](FakeIo &o, std::vector<int> *to = nullptr) {	// the pulls of x0 it sent since the last look
		std::vector<Msg> out;
		for (const auto &[x, m] : o.out) {
			std::vector<PullItem> ws;
			if (m.h.type == K_PULL && unpack_wants(m.data, ws) && ws.size() == 1 && ws[0].name == x0 && ws[0].how == WANT_THESE) {
				out.push_back(m);
				if (to)
					to->push_back(x);
			}
		}
		o.out.clear();
		return out;
	};
	auto wanted = [&](const Msg &m) {
		std::vector<PullItem> ws;
		std::vector<int> v;
		if (unpack_wants(m.data, ws))
			for (int i = 0; i < ws[0].count; i++)
				if (ws[0].wants(i))
					v.push_back(i);
		return v;
	};
	FakeIo io3;
	auto s = storer(io3);
	uint64_t t3 = 3 * S;
	int most = 0;		// the most pieces it had asked and not come
	auto in = [&](Node &x, const Msg &m) {
		x.message(t3 += 1000, Msg(m));
		if (x.requests().count(1) && x.requests().at(1).incoming.has(x0))
			most = std::max(most, x.requests().at(1).incoming.of(x0)->asked.waiting);
	};
	for (int i = 0; i < b; i++)	// piece 5 lost on the way
		if (i != 5)
			in(*s, to3[i]);
	std::vector<int> dst;
	std::vector<Msg> a = asks(io3, &dst);
	const int window = s->down().window(s->down().trip_of(4));
	CHECK(s->requests().at(1).incoming.has(x0) && !a.empty() && dst == std::vector<int>(a.size(), 4) && wanted(a[0]).front() == b &&
	      window > b && most <= window);
	Msg other = to3[b - 1];	// the same piece of node 0's copy: not taken
	other.h.src = 0;
	other.h.part = (other.h.part & 0xffff0000u) | (uint32_t)(b + 3);
	in(*s, other);
	CHECK(!s->requests().at(1).incoming.of(x0)->has(b + 3) && s->counts().pieces_wrong == 1);
	// node 4 answers each ask, from its bytes; node 3 asks on as they come, piece 5 first again, until it has it
	io.out.clear();
	std::vector<int> fives;
	for (int round = 0; round < 1000 && !a.empty(); round++) {
		std::vector<Msg> next;
		for (const Msg &m : a) {
			const std::vector<int> w = wanted(m);
			fives.push_back((int)std::count(w.begin(), w.end(), 5));
			n.message(t3, Msg(m));
			for (int i = 0; i < 100 && !n.transport().up.queued().empty(); i++)
				n.woken(std::max(n.transport().up.free_at(), t3));
			for (const auto &[x, p] : io.out)
				if (x == 3 && p.h.type == K_CHECKPOINT)
					in(*s, p);
			io.out.clear();
			for (const Msg &k : asks(io3))
				next.push_back(k);
		}
		a = std::move(next);
	}
	CHECK(!s->requests().at(1).incoming.has(x0) && s->checkpoints().holds(1, 0, 0) && io3.flash.at({ 1, 0, 0 }) == io.flash.at({ 1, 0, 0 }) &&
	      io.reads.empty() && most <= window && std::count(fives.begin(), fives.end(), 1) == 1 && fives[0] == 0 && s->counts().repaired == 1);
	// node 3's copy out (its last piece has left node 4); node 7's from the bytes that were here, none read
	CHECK(n.requests().at(1).checkpointing.out() == 0 && n.counts().checkpoints_pushed == 2 && io.reads.empty());
	// The last pieces of an ask lost: asked again once nothing came for quiet_ms and a trip, those first
	{
		FakeIo io3b;
		auto s2 = storer(io3b);
		t3 = 4 * S;
		for (int i = 0; i < b; i++)
			in(*s2, to3[i]);
		std::vector<Msg> k = asks(io3b);
		CHECK(k.size() == 1);
		const std::vector<int> w = wanted(k[0]);
		n.message(t3, Msg(k[0]));
		for (int i = 0; i < 100 && !n.transport().up.queued().empty(); i++)
			n.woken(std::max(n.transport().up.free_at(), t3));
		std::vector<Msg> ps;
		for (const auto &[x, p] : io.out)
			if (x == 3 && p.h.type == K_CHECKPOINT)
				ps.push_back(p);
		io.out.clear();
		CHECK(ps.size() == w.size() && w.size() > 2);
		for (size_t i = 0; i + 2 < ps.size(); i++)
			in(*s2, ps[i]);
		std::vector<Msg> more = asks(io3b);	// asked on as they came: not the two lost
		const uint64_t last = t3, due = last + ms_ns(set.quiet_ms) + s2->down().trip_of(4);
		for (uint64_t u = last + s2->tick_ns(); u < due; u += s2->tick_ns())
			s2->tick(u);
		CHECK(asks(io3b).empty());
		s2->tick(due);
		std::vector<Msg> again = asks(io3b);
		CHECK(!again.empty() && wanted(again[0])[0] == w[w.size() - 2] && wanted(again[0])[1] == w[w.size() - 1]);
	}
	// Node 4 not answering (its answers behind what crosses the network before them): what came is kept. Taken
	// for lost after quiet_ms and a trip from the last piece, then asked again each ask_after_ms, not each quiet_ms;
	// what came goes once node 4, there (heard from: here a piece it has, again), has sent no piece missing for gone_ms
	{
		FakeIo io3c;
		auto s3 = storer(io3c);
		uint64_t u = 5 * S;
		for (int i = 0; i < b; i++)
			if (i != 5)
				s3->message(u += 1000, Msg(to3[i]));
		const uint64_t last = u;
		auto pulls = [&] { return (int)asks(io3c).size(); };
		CHECK(pulls() >= 1);
		const uint64_t quiet = ms_ns(set.quiet_ms) + s3->down().trip_of(4), wait = ms_ns(set.ask_after_ms), gone = ms_ns(set.gone_ms);
		uint64_t t1 = 0;
		int lost = 0;
		for (u = last + s3->tick_ns(); u < last + quiet + 2 * s3->tick_ns() && !lost; u += s3->tick_ns()) {
			s3->tick(u);
			if ((lost = pulls()))
				t1 = u;
		}
		CHECK(lost == 1 && t1 >= last + quiet);
		auto heard = [&](uint64_t at) {	// node 4 there
			if ((at - last) % (100 * MS) < s3->tick_ns())
				s3->message(at, Msg(to3[0]));
		};
		int early = 0, again = 0;
		bool kept = true;
		for (u = t1 + s3->tick_ns(); u < last + gone - MS; u += s3->tick_ns()) {
			heard(u);
			s3->tick(u);
			(u < t1 + wait ? early : again) += pulls();
			kept = kept && s3->requests().at(1).incoming.has(x0);
		}
		const int most_again = (int)((last + gone - MS - t1) / wait);
		CHECK(early == 0 && again >= most_again - 1 && again <= most_again && kept && s3->contacts().there(4, s3->clock().now()));
		for (; u < last + gone + wait && s3->requests().at(1).incoming.has(x0); u += s3->tick_ns()) {
			heard(u);
			s3->tick(u);
		}
		CHECK(!s3->requests().at(1).incoming.has(x0) && u > last + gone && u <= last + gone + 2 * s3->tick_ns() && s3->contacts().there(4, s3->clock().now()));
	}
	// One it takes no more, no piece of it coming since (here: it came to hold that checkpoint another way): what came
	// of it goes, nothing more of it is asked
	{
		FakeIo io3d;
		auto s4 = storer(io3d);
		uint64_t u = 6 * S;
		for (int i = 0; i < b; i++)
			if (i != 5)
				s4->message(u += 1000, Msg(to3[i]));
		CHECK(s4->requests().at(1).incoming.has(x0) && s4->keeps_checkpoint(s4->requests().at(1), 0, 0));
		ProtocolTest::checkpoints(*s4).keep(1, 0, 0, io.flash.at({ 1, 0, 0 }));
		io3d.out.clear();
		s4->tick(u += ms_ns(set.quiet_ms) + MS);
		int pulls = 0;
		for (const auto &[x, m] : io3d.out)
			pulls += m.h.type == K_PULL;
		CHECK(!s4->keeps_checkpoint(s4->requests().at(1), 0, 0) && !s4->requests().at(1).incoming.has(x0) && pulls == 0);
	}
	auto relayed = [](int src, int pos, const Msg &m) {	// m passed on by node src to node pos
		Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
		w.h.src = src;
		w.h.pos = pos;
		w.data = pack_inner(m);
		return w;
	};
	auto answers = [&](int *through, int *straight) {	// node 4's pieces to node 3 since the last look
		std::set<int> via;
		*straight = 0;
		for (const auto &[x, m] : io.out) {
			Msg inner;
			if (m.h.type == K_RELAY && m.h.pos == 3 && relay_unwrap(m, inner) && inner.h.type == K_CHECKPOINT && inner.h.part) {
				via.insert(x);
				through[0]++;
			} else if (x == 3 && m.h.type == K_CHECKPOINT && m.h.part)
				(*straight)++;
		}
		io.out.clear();
		through[1] = via.size() == 1 ? *via.begin() : via.empty() ? -1 : -2;
	};
	// Its pieces passed on by node 1 (node 4's datagrams to node 3 do not come straight): the rest asked the way they
	// come, through node 1 alone, one copy of each ask; node 4 answers it back through node 1, nothing straight
	{
		FakeIo io3e;
		auto s5 = storer(io3e);
		uint64_t u = 8 * S;
		for (int i = 0; i < b; i++)
			s5->message(u += 1000, relayed(1, 3, to3[i]));
		std::vector<Msg> via1;
		int other = 0;
		for (const auto &[x, m] : io3e.out) {
			Msg inner;
			if (x == 1 && m.h.type == K_RELAY && m.h.pos == 4 && relay_unwrap(m, inner) && inner.h.type == K_PULL)
				via1.push_back(inner);
			else
				other += m.h.type == K_PULL || m.h.type == K_RELAY;
		}
		CHECK(via1.size() == 1 && other == 0 && wanted(via1[0]).front() == b);
		io.out.clear();
		n.message(u += 1000, relayed(1, 4, via1[0]));
		io.give_reads(n, u);	// its bytes read again, if they are no longer kept
		for (int i = 0; i < 100 && !n.transport().up.queued().empty(); i++)
			n.woken(std::max(n.transport().up.free_at(), u));
		int through[2] = { 0, -1 }, straight = 0;
		answers(through, &straight);
		CHECK(through[0] == (int)wanted(via1[0]).size() && through[1] == 1 && straight == 0);
	}
	// Asked straight by node 3, which says it does not hear node 4 (direct_both_ways): node 4 answers straight and through
	// one other node too, as it does a value, not through every node a question to node 3 would go through
	{
		set.direct_both_ways = true;
		FakeIo io3f;
		auto s6 = storer(io3f);
		uint64_t u = 9 * S;
		for (int i = 0; i < b; i++)
			s6->message(u += 1000, Msg(to3[i]));
		std::vector<Msg> k = asks(io3f);
		CHECK(k.size() == 1);
		for (int x : { 0, 2, 5, 6 }) {	// nodes node 4 hears: a question to node 3 would go through four nodes
			NodeRecord rx = r0;
			rx.shard = lay.home(x);
			n.message(u += 1000, record_msg(rx, x));
		}
		CHECK(ProtocolTest::transport(n).relays(3, set.relays).size() == 4);
		Msg m = k[0];
		m.h.flags = (uint16_t)(m.h.flags & ~HEARD);	// node 3 does not hear node 4
		io.out.clear();
		n.message(u += 1000, std::move(m));
		io.give_reads(n, u);
		for (int i = 0; i < 100 && !n.transport().up.queued().empty(); i++)
			n.woken(std::max(n.transport().up.free_at(), u));
		int through[2] = { 0, -1 }, straight = 0;
		answers(through, &straight);
		CHECK(straight == (int)wanted(k[0]).size() && through[0] == straight && through[1] >= 0);
		set.direct_both_ways = false;
	}
	// Node 4's link up busy for long (what it sends first, its values, goes first): what node 3 asks waits there.
	// Asked again, it is not queued again, and node 3 is told it is coming and for how long (NAME_COMING); node 3
	// keeps what came, asks nothing more of it before then, and takes node 4 for gone only gone_ms after that
	{
		for (int i = 0; i < 100 && !n.transport().up.queued().empty(); i++)
			n.woken(std::max(n.transport().up.free_at(), 11 * S));
		FakeIo io3g;
		auto s7 = storer(io3g);
		uint64_t u = 12 * S;
		for (int i = 0; i < b; i++)
			s7->message(u += 1000, Msg(to3[i]));
		std::vector<Msg> k = asks(io3g);
		CHECK(k.size() == 1);
		io.out.clear();
		ProtocolTest::transport(n).up.set_free_at(u + 20 * S);
		const size_t before = n.transport().up.queued().size();
		n.message(u += 1000, Msg(k[0]));
		const size_t queued = n.transport().up.queued().size() - before;
		CHECK(queued == wanted(k[0]).size() && io.out.empty());	// they come: nothing said
		n.message(u += 1000, Msg(k[0]));	// asked again
		NodeRecord r;
		std::vector<ValueName> names;
		CHECK(n.transport().up.queued().size() == before + queued && io.out.size() == 1 && io.out[0].first == 3 &&
		      why_of(io.out[0].second) == REC_NO && unpack_record(io.out[0].second.data, r, names) &&
		      names == (std::vector<ValueName>{ ValueName{ (uint8_t)(V_CHECKPOINT | NAME_COMING), 0, 0, 0 } }) &&
		      io.out[0].second.h.aux >= 20000);
		const uint64_t told = u + (uint64_t)(io.out[0].second.h.aux - 1) * MS;
		s7->message(u += 1000, Msg(io.out[0].second));
		CHECK(s7->requests().at(1).incoming.of(x0)->asked.told >= told);
		const uint64_t gone = ms_ns(set.gone_ms);
		uint64_t heard_t = u;
		int early = 0;
		for (u += s7->tick_ns(); u < told + gone - MS; u += s7->tick_ns()) {
			if (u - heard_t >= 100 * MS) {	// node 4 there
				s7->message(u, Msg(to3[0]));
				heard_t = u;
			}
			s7->tick(u);
			if (u < told)
				early += (int)asks(io3g).size();
			if (!s7->requests().at(1).incoming.has(x0))
				break;
		}
		CHECK(early == 0 && s7->requests().at(1).incoming.has(x0) && s7->contacts().there(4, s7->clock().now()));
		for (; u < told + gone + 2 * ms_ns(set.quiet_ms) + S && s7->requests().at(1).incoming.has(x0); u += s7->tick_ns()) {
			if (u - heard_t >= 100 * MS) {
				s7->message(u, Msg(to3[0]));
				heard_t = u;
			}
			s7->tick(u);
		}
		CHECK(!s7->requests().at(1).incoming.has(x0) && u >= told + gone);
	}
	CHECK(!io.logged("WRONG") && !io3.logged("WRONG"));
}

// Take and keep, the test fixture: node 4 on shard 0 (stage 0), its pusher; node 0 on shard 0 too; the storers of shard
// 0 off it in turn (by node number); request 1, of one prompt token, its step 0 done
namespace {
struct Pusher {
	Layout lay;
	Settings set;
	FakeIo io;
	std::unique_ptr<Node> n;
	std::vector<int> st;
	uint64_t t = 2 * S + 1;
	NodeRecord r0;	// node 0's
	explicit Pusher(int every)
	{
		lay = ring_layout(2, 2, 8, 3, 0);
		set = settings_for_tests();
		set.assign_guard = false;
		set.checkpoint_every = every;
		n = std::make_unique<Node>(lay, default_link, set, 4, io, io);
		n->start(1 * S, 1, lay.stores[4]);
		n->loaded(1 * S + 1, n->membership().load_epoch(), true);
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		r0.shard = 0;
		r0.ready = true;
		r0.version = 1u << 20;
		n->message(2 * S, record_msg(r0, 0));
		st = n->directory().storers_off(0);
		std::sort(st.begin(), st.end());
		n->message(2 * S, request_msg(q, make_attempt(1, -1), 8));
		StepResult d;
		d.hidden = { 1 };
		n->done(t, n->membership().load_epoch(), 1, c().state.version(), 0, std::move(d));
		io.out.clear();
	}
	NodeRequest &c() { return ProtocolTest::requests(*n).at(1); }
	void take(int32_t step)	// its checkpoint at that step
	{
		ProtocolTest::done(c().state) = step;
		ProtocolTest::taking(c().checkpointing) = step;
		n->snapshot_ready(t, n->membership().load_epoch(), 1, c().state.version(), c().state.n_past(), std::vector<char>(60000, (char)(7 + step)));
	}
	// the checkpoints' pieces sent since the last look: (step, to, index), in the order sent
	std::vector<std::tuple<int, int, int>> sent;
	void look()
	{
		for (const auto &[x, m] : io.out)
			if (m.h.type == K_CHECKPOINT && m.h.to == 0 && m.h.part)
				sent.emplace_back((int)m.h.step, x, (int)(m.h.part & 0xffff));
		io.out.clear();
	}
	void drain()	// the link free until nothing waits, the storage reading at once
	{
		for (int i = 0; i < 1000 && (!n->transport().up.queued().empty() || !io.reads.empty()); i++) {
			io.give_reads(*n, t);
			if (!n->transport().up.queued().empty())
				n->woken(std::max(n->transport().up.free_at(), t));
			look();
		}
		t = std::max(t, n->transport().up.free_at());
	}
	// the copies begun, in order: (step, to) of each first piece
	std::vector<std::pair<int, int>> begun() const
	{
		std::vector<std::pair<int, int>> v;
		for (const auto &[s, x, i] : sent)
			if (i == 0)
				v.emplace_back(s, x);
		return v;
	}
	Msg ask(int src, int32_t step, int first, int count)	// pieces first .. first + count - 1 of a checkpoint
	{
		PullItem w;
		w.name = ValueName{ V_CHECKPOINT, 0, 0, step };
		w.how = WANT_THESE;
		w.count = (uint16_t)pieces_in(io.flash.at({ 1, 0, step }).size(), default_link.datagram_max);
		w.first = (uint16_t)first;
		w.pieces.assign((size_t)(count + 7) / 8, 0);
		for (int k = 0; k < count; k++)
			w.pieces[(size_t)k / 8] |= (uint8_t)(1u << (k % 8));
		Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = src;
		m.h.aux = 1;
		m.data = pack_wants({ w });
		return m;
	}
};
}

// Take and keep: a pusher's link serves its copies in the order begun, behind everything else it sends. A copy begins
// once none on its way has pieces waiting (the link has room): while the link is busy, the first waits alone; then each
// storer's in turn, one after another, none held back by one whose storer asks nothing. What storers ask of copies
// begun before goes ahead of what they ask of those begun after, and an answer to a pull ahead of both. A checkpoint
// taken while the link is busy is not kept for its copy: read again when it begins, it goes as the copy it is
// (pushed), straight to its storer, not through another node too though the storer is not heard (no one asked for it)
void test_push_copies_in_turn()
{
	Pusher p(1);
	Node &n = *p.n;
	const std::vector<int> &st = p.st;
	CHECK(st.size() >= 3);
	const int b = n.link.burst_pieces();
	ProtocolTest::transport(n).up.set_free_at(p.t + 5 * S);	// the link busy with values for 5 s
	p.take(0);
	CHECK(p.c().checkpointing.copies().size() == 1 && p.c().checkpointing.copies()[0].to == st[0] && n.transport().up.queued().size() == (size_t)b);
	p.t += 5 * S;
	p.drain();
	std::vector<std::pair<int, int>> each;
	for (int x : st)
		each.emplace_back(0, x);
	CHECK(p.begun() == each && p.sent.size() == st.size() * (size_t)b && p.c().checkpointing.copies().size() == st.size());
	for (size_t k = 0; k < p.sent.size(); k++)	// one burst after another
		CHECK(std::get<1>(p.sent[k]) == st[k / (size_t)b]);
	// the link busy again: st[1] asks of its copy, then st[0] of its, then node 5 pulls the whole
	p.sent.clear();
	ProtocolTest::transport(n).up.set_free_at(p.t + S);
	n.message(p.t, p.ask(st[1], 0, b, 4));
	n.message(p.t, p.ask(st[0], 0, b, 4));
	{
		Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.data = pack_names({ ValueName{ V_CHECKPOINT, 0, 0, 0 } });
		n.message(p.t, std::move(m));
	}
	p.t += S;
	p.drain();
	std::vector<int> to;
	for (const auto &[s, x, i] : p.sent)
		to.push_back(x);
	std::vector<int> want(to.size() - 8, 5);
	want.insert(want.end(), 4, st[0]);
	want.insert(want.end(), 4, st[1]);
	CHECK(to.size() > 8 && to == want);
	// step 1 taken while the link is busy and a copy's pieces wait: its bytes not kept; once there is room, its copy
	// to st[0] begins, read again, and goes straight; node 0 is heard, st[0] never directly (direct_both_ways)
	p.set.direct_both_ways = true;
	p.sent.clear();
	ProtocolTest::transport(n).up.set_free_at(p.t + S);
	n.message(p.t, p.ask(st[2], 0, b, 4));
	p.take(1);
	CHECK(!n.transport().up.bytes(1, ValueName{ V_CHECKPOINT, 0, 0, 1 }) && p.io.reads.empty());
	const uint64_t answered = n.counts().checkpoints_answered, pushed = n.counts().checkpoints_pushed_bytes;
	for (uint64_t u = p.t; u <= p.t + 3 * S; u += 100 * MS)
		n.message(u, record_msg(p.r0, 0));
	p.t += 3 * S;
	int relayed = 0;
	for (int i = 0; i < 1000 && (!n.transport().up.queued().empty() || !p.io.reads.empty()); i++) {
		p.io.give_reads(n, p.t);
		if (!n.transport().up.queued().empty())
			n.woken(std::max(n.transport().up.free_at(), p.t));
		for (const auto &[x, m] : p.io.out)
			relayed += m.h.type == K_RELAY;
		p.look();
	}
	CHECK(std::find(p.begun().begin(), p.begun().end(), std::make_pair(1, st[0])) != p.begun().end() && relayed == 0 &&
	      n.counts().checkpoints_answered == answered && n.counts().checkpoints_pushed_bytes > pushed);
	p.set.direct_both_ways = false;
	CHECK(!p.io.logged("WRONG"));
}

// Take and keep: the checkpoint whose copies go next: the newest a node could start from were the shard lost now (up to
// Get's bound as the pusher knows it), past those out or on their way; else the oldest such; else the newest to more
// storers; the bytes of two checkpoints at most held for the copies at once (given lately or being read). Steps 0 to 4
// taken while the link is busy (the copy of step 0 to st[0] waiting); the last stage at 2; the storers ask nothing:
// once the link is free, step 2 (not 1: older than the newest of use) to st[1], then none (0 and 2 given); ask_after_ms
// after step 0's pieces left, 3 (past the bound: the oldest first) to st[2], then 4 to st[3], and 4 to the others at
// once, its bytes held already (3's and 4's: two) while 3's are still held; step 1 to none
void test_push_choose()
{
	Pusher p(1);
	Node &n = *p.n;
	const std::vector<int> &st = p.st;
	CHECK(st.size() == 4);
	ProtocolTest::transport(n).up.set_free_at(p.t + 5 * S);
	for (int32_t step = 0; step <= 4; step++)
		p.take(step);
	CHECK(p.c().checkpointing.copies().size() == 1 && p.c().checkpointing.copies()[0].step == 0);
	p.c().peers.heard_top(2);	// the last stage has done step 2
	p.t += 5 * S;
	p.drain();
	CHECK(p.begun() == (std::vector<std::pair<int, int>>{ { 0, st[0] }, { 2, st[1] } }));
	const uint64_t after = ms_ns(n.set.ask_after_ms);
	auto until = [&](int32_t step, int x) {
		const Uplink::OutgoingBulk *o = n.transport().up.going_of({ 1, ValueName{ V_CHECKPOINT, 0, 0, step }, x });
		return o ? o->until : 0;
	};
	const uint64_t until0 = until(0, st[0]), until2 = until(2, st[1]);
	CHECK(until0 > 0 && until2 >= until0 && until2 + after < until0 + 2 * after);
	p.sent.clear();
	std::vector<uint64_t> at;	// when each copy begun went
	uint64_t until3 = 0;
	bool two = true;
	for (uint64_t u = p.t; u <= p.t + 3 * S; u += 25 * MS) {
		n.tick(u);
		p.io.give_reads(n, u);
		if (n.transport().up.free_at() <= u)
			n.woken(u);
		p.look();
		while (at.size() < p.begun().size())
			at.push_back(u);
		if (!until3)
			until3 = until(3, st[2]);
		std::set<int32_t> held = n.transport().up.checkpoints_given(1, 0, u, after);
		for (const auto &c : p.c().checkpointing.copies())
			if (n.checkpoints().read_for_copy_to(1, 0, c.step, c.to))
				held.insert(c.step);
		two = two && held.size() <= 2;
	}
	const std::vector<std::pair<int, int>> v = p.begun();
	CHECK(two && v == (std::vector<std::pair<int, int>>{ { 3, st[2] }, { 4, st[3] }, { 4, st[0] }, { 4, st[1] }, { 4, st[2] } }));
	CHECK(at.size() == 5 && at[0] >= until0 + after && at[0] <= until0 + after + 50 * MS && at[4] <= at[0] + 150 * MS &&
	      until3 > at[0] && until3 + after > at[4]);
	CHECK(!p.io.logged("WRONG"));
}

// Take and keep: a storer takes a copy only if its storage has room for it after what waits to be written and the
// copies coming to it. With room for one copy coming: the first's pieces taken and the rest asked; a second's not, nor
// asked for; once the first is whole (put, written at once here), a third taken
void test_copy_room()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node s(lay, default_link, set, 3, io, io);	// stores shard 0, off it; node 4, on it, pushes
	s.start(1 * S, 1, lay.stores[3]);
	s.loaded(1 * S + 1, s.membership().load_epoch(), true);
	const size_t bytes = 60000, max = (size_t)default_link.datagram_max;
	io.flash_room = pieces_in(bytes, max) * max;
	auto copy = [&](int32_t step) {	// node 4's copy of X(0, step), in pieces
		Msg m = make_msg((uint16_t)K_CHECKPOINT, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 4;
		set_name(m.h, ValueName{ V_CHECKPOINT, 0, 0, step });
		m.data.assign(bytes, (char)(1 + step));
		return pieces_of(std::move(m), max);
	};
	auto asked = [&](int32_t step) {	// pulls of X(0, step) sent since the last look
		bool any = false;
		for (const auto &[x, m] : io.out) {
			std::vector<PullItem> ws;
			if (m.h.type == K_PULL && unpack_wants(m.data, ws))
				for (const PullItem &w : ws)
					any = any || w.name == ValueName{ V_CHECKPOINT, 0, 0, step };
		}
		return any;
	};
	const std::vector<Msg> a = copy(0), b = copy(2), d = copy(4);
	CHECK(a.size() > 2 && a[0].h.part >> 16 == a.size());
	uint64_t t = 3 * S;
	s.message(t += MS, Msg(a[0]));
	s.message(t += MS, Msg(b[0]));
	for (int i = 0; i < 40; i++)
		s.woken(t += 25 * MS);
	const NodeRequest &c = s.requests().at(1);
	CHECK(c.incoming.has(ValueName{ V_CHECKPOINT, 0, 0, 0 }) && !c.incoming.has(ValueName{ V_CHECKPOINT, 0, 0, 2 }) &&
	      s.counts().copies_refused == 1 && asked(0) && !asked(2));
	for (size_t i = 1; i < a.size(); i++)
		s.message(t += MS, Msg(a[i]));
	CHECK(!c.incoming.has(ValueName{ V_CHECKPOINT, 0, 0, 0 }) && io.flash.count({ 1, 0, 0 }) && io.flash.at({ 1, 0, 0 }).size() == bytes);
	s.message(t += MS, Msg(d[0]));
	CHECK(c.incoming.has(ValueName{ V_CHECKPOINT, 0, 0, 4 }) && s.counts().copies_refused == 1);
	CHECK(!io.logged("WRONG"));
}

// Take and keep: a copy whose pieces waited behind the values is on its way until its storer has asked nothing of it
// for gone_ms after the last of it left, though what is on its way is forgotten ask_after_ms after it left; then it ends
void test_push_copy_clock()
{
	Pusher p(1);
	Node &n = *p.n;
	const uint64_t busy = 5 * S;	// the link up has values to send for that long
	ProtocolTest::transport(n).up.set_free_at(p.t + busy);
	const uint64_t begun = p.t;
	p.take(0);
	const int x = p.st[0];
	auto on = [&] {
		return std::any_of(p.c().checkpointing.copies().begin(), p.c().checkpointing.copies().end(), [&](const auto &k) { return k.to == x; });
	};
	CHECK(on());
	uint64_t u = p.t, left = 0;
	for (; u <= begun + busy + 2 * ms_ns(n.set.gone_ms) && on(); u += 25 * MS) {
		n.tick(u);
		if (n.transport().up.free_at() <= u)
			n.woken(u);
		p.look();
		if (!left && std::any_of(p.sent.begin(), p.sent.end(), [&](const auto &e) { return std::get<1>(e) == x; }))
			left = u;
	}
	CHECK(left >= begun + busy && !on() && u >= left + ms_ns(n.set.gone_ms) && u <= left + ms_ns(n.set.gone_ms) + S);
	CHECK(!n.transport().up.pushed({ 1, ValueName{ V_CHECKPOINT, 0, 0, 0 }, x }));
	CHECK(!p.io.logged("WRONG"));
}

// Take and keep: a node that becomes its shard's pusher (the node ahead of it, which pushed, gone) sends the newest
// checkpoint it holds within the bound to each storer in turn, though it takes none then
void test_push_new_pusher()
{
	Pusher p(1);
	Node &n = *p.n;
	NodeRequest &c = p.c();
	PeerStatus ahead;	// node 0, on the shard too, two steps ahead: it pushes
	ahead.attempt = c.attempt;
	ahead.usable = true;
	ahead.done = 4;
	ahead.at = p.t;
	c.peers.record_in(0, ahead);
	for (int32_t step = 0; step <= 2; step++)
		p.take(step);
	p.drain();
	CHECK(!pushes_by_record(n, c, n.id, true) && p.sent.empty() && c.checkpointing.copies().empty());
	c.peers.heard_top(2);	// the last stage has done step 2
	const uint64_t until = p.t + 4 * ms_ns(n.set.poll_ms);
	for (uint64_t u = p.t; u <= until; u += 25 * MS) {	// node 0 heard of no more
		n.tick(u);
		p.io.give_reads(n, u);
		if (n.transport().up.free_at() <= u)
			n.woken(u);
		p.look();
	}
	CHECK(pushes_by_record(n, c, n.id, true));
	const std::vector<std::pair<int, int>> v = p.begun();
	CHECK(v.size() == p.st.size());
	for (size_t k = 0; k < v.size() && k < p.st.size(); k++)
		CHECK(v[k] == std::make_pair(2, p.st[k]));
	CHECK(!p.io.logged("WRONG"));
}

// The steps a checkpoint is taken at: in the prompt after every chunks_kept chunks (prompt_checkpoints), at its last
// step and every checkpoint_every tokens after, never at the request's last step; none without checkpoints
void test_checkpoint_steps()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.checkpoint_every = 8;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);
	auto steps = [&](int32_t M, int32_t last) {	// a request of M steps of prompt, its last step `last`
		std::vector<int32_t> v;
		for (int32_t i = -1; i <= last + 1; i++)
			if (Checkpointing::checkpoint_step(i, M, last, n.set))
				v.push_back(i);
		return v;
	};
	CHECK(steps(7, 30) == (std::vector<int32_t>{ 0, 1, 2, 3, 4, 5, 6, 14, 22 }));	// steps 0-6 the prompt's chunks;
	// chunks_kept 1: every chunk
	set.chunks_kept = 3;
	CHECK(steps(7, 30) == (std::vector<int32_t>{ 2, 5, 6, 14, 22 }));
	set.chunks_kept = Settings{}.chunks_kept;	// the settings' 16: a prompt of 7 chunks takes none before its last
	CHECK(set.chunks_kept == 16 && steps(7, 30) == (std::vector<int32_t>{ 6, 14, 22 }));
	CHECK(steps(40, 60) == (std::vector<int32_t>{ 15, 31, 39, 47, 55 }));	// 40: after its 16th and 32nd, and at its last
	set.chunks_kept = 3;
	set.prompt_checkpoints = false;
	CHECK(steps(7, 30) == (std::vector<int32_t>{ 6, 14, 22 }));
	set.prompt_checkpoints = true;
	set.checkpoint_every = 0;
	CHECK(steps(7, 30).empty());
}
