// Tests of who holds a value and who is to make it (protocol/exchange/holders.h): a shard's weights of a node whose
// storage holds them besides the layout's, wherever it is, as its entry in the roster says; a node's counterpart of
// those that are there; a log's value of the stage's nodes; how far the nodes' logs are, and who has the request; the
// turn of a node come from another stage.
#include <algorithm>
#include <cstdint>
#include <format>
#include <tuple>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "protocol/exchange/asking.h"
#include "protocol/exchange/holders.h"
#include "tests/check.h"
#include "tests/protocol/exchange/peers_fixture.h"

using namespace protocol;
using namespace peers_fixture;

// node 2 pulled shard 1's weights and is on shard 0 again: node 1, whose storage was emptied, asks it for them, as it says
// so itself
TEST(holders_weights_of_who_holds_them)
{
	World w;
	const Name n = weights_name(1, 0);
	CHECK(w.candidates(n, 10000) == (std::vector<int32_t>{ 3 }));
	w.says(2, 0, 2, 9000, 10000, 1);
	CHECK(w.candidates(n, 10000) == (std::vector<int32_t>{ 3, 2 }));
	w.says(2, 0, 2, 9500, 10500);	// it holds them no more
	CHECK(w.candidates(n, 10500) == (std::vector<int32_t>{ 3 }));
}

// How many store a shard's weights is counted of those that answer and say so: none heard, none; the layout's node
// once it answers; and one that pulled them besides
TEST(holders_how_many_store_a_shards_weights)
{
	World w;
	const Name n = weights_name(1, 0);
	const auto storing = [&](uint64_t now) { return At{ w, now }.holders.storing(n, now); };
	CHECK(storing(100) == 0);
	w.says(3, 1, 2, 150, 200);
	CHECK(storing(300) == 1);
	w.says(2, 0, 2, 250, 300, 1);
	CHECK(storing(400) == 2);
	w.says(2, 0, 2, 350, 400);	// it holds them no more
	CHECK(storing(500) == 1);
}

// ... and as another node, node 0, tells of it by its entry in the roster, this node never having heard it
TEST(holders_who_stores_a_shard_is_told)
{
	const Name weights = weights_name(1, 0);
	auto tells = [](World &w, uint64_t now) {
		Datagram d;
		d.from = 0;
		d.stamp = Stamp{ Life{ 1, 5 }, now };
		d.echo = Stamp{ w.peers.ev.life, now - 50 };
		Listing e{ 2, Life{ 1, 7 }, 1, 0, {}, {} };
		e.storage.hold_besides(1);
		d.entries = { e };
		w.hear(d, now);
	};
	World w;
	w.says(3, 1, 2, 150, 200);
	CHECK(w.candidates(weights, 300) == (std::vector<int32_t>{ 3 }));
	const uint64_t changes = w.peers.roster.changes();
	tells(w, 300);
	CHECK(w.candidates(weights, 300) == (std::vector<int32_t>{ 3, 2 }) && w.peers.roster.changes() > changes);
	w.says(2, 0, 2, 350, 400);	// it holds them no more
	CHECK(w.candidates(weights, 400) == (std::vector<int32_t>{ 3 }));
	tells(w, 450);			// (its entry before, told again: the later one stands)
	CHECK(w.candidates(weights, 450) == (std::vector<int32_t>{ 3 }));
}

// A node's counterpart is of the nodes that are there (Holders::counterpart): node 1, the first of shard 1's, takes what
// stage 0 hands on of the first of shard 0's that it does not take as gone and whose entry in the roster has it on
// that shard. Node 0 not known alive for a timeout, while node 1 hears others: of node 2. Node 2 says it is on shard 1
// since: of node 4, which answers
TEST(holders_counterpart_of_those_there)
{
	World w(8);	// shard 0: nodes 0, 2, 4, 6; shard 1: nodes 1, 3, 5, 7
	const Name n = handed_name(w.request, 0, 3);
	const auto own = [&](uint64_t now) {
		w.peers.take_changed(now);	// (who is gone is brought up as a node settles: Node::settle)
		return At{ w, now }.holders.counterpart(Want{ n });
	};
	CHECK(own(100) == 0);
	w.says(2, 0, 3, 150, 200);
	CHECK(own(300) == 0);	// (not gone yet)
	for (uint64_t t = 200 + T / 8; t <= T + 200; t += T / 8)
		w.says(2, 0, 3, t - 50, t);
	CHECK(w.peers.hearsay.gone(0, T + 300) && !w.peers.hearsay.gone(2, T + 300) && own(T + 300) == 2);
	w.says(4, 0, 3, T + 240, T + 290);
	w.says(2, 1, 3, T + 250, T + 300);
	CHECK(w.peers.placement.on(2, 1) && own(T + 400) == 4);
	// on no shard, it has none
	CHECK(At(w, T + 400, -1).holders.counterpart(Want{ n }) == -1);
}

// A value wanted to fill its stage's log (Want::peer) is asked of the stage's nodes alone: node 1, on stage 1, takes what
// stage 0 hands on of stage 0's nodes and of its own stage's for a step of its own, and of its own stage's alone for its
// log. And how far its stage's nodes say their logs are put (Far::most): none while none of them says anything of the lane;
// then the most of those that answer, whatever a node of another stage says
TEST(holders_a_logs_value_is_of_the_stages_nodes)
{
	World w(8);	// shard 0: nodes 0, 2, 4, 6; shard 1: nodes 1, 3, 5, 7
	const Name n = handed_name(w.request, 0, 3);
	Want fill{ n };
	fill.peer = true;
	CHECK(w.candidates(n, 100) == (std::vector<int32_t>{ 0, 2, 4, 6, 3, 5, 7 }));
	CHECK(At(w, 100).holders.all(fill) == (std::vector<int32_t>{ 3, 5, 7 }));
	CHECK(w.far(100).most(1) == NONE);
	w.log_to = 5;
	w.says(3, 1, 5, 150, 200);
	CHECK(w.far(210).most(1) == 5);
	w.log_to = 9;
	w.says(5, 1, 9, 250, 300);
	w.log_to = 12;
	w.says(2, 0, 12, 350, 400);	// (of stage 0)
	CHECK(w.far(410).most(1) == 9 && w.far(410).most(0) == 12);
}

// How far the logs are, brought up to what a node at a time says, is asked as by going through them all: the farthest of a
// stage; the first of those that hold a step, from a place on, those whose log has just come to it before those farther;
// the farthest of those that do not hold it yet
TEST(holders_how_far_the_logs_are)
{
	uint32_t draw = 4321;
	const auto one_of = [&](uint32_t n) { return (draw = draw * 1103515245u + 12345u) / 65536u % n; };
	const int stages = 3, nodes = 40;
	Far far(stages, nodes);
	std::vector<std::pair<int, int32_t>> at((size_t)nodes, { -1, NONE });
	for (int k = 0; k < 4000; k++) {
		const int32_t x = (int32_t)one_of(nodes);
		at[(size_t)x] = { (int)one_of(stages + 1) - 1, (int32_t)one_of(9) - 1 };
		far.says(x, at[(size_t)x].first, at[(size_t)x].second);
		const int g = (int)one_of(stages);
		const int32_t step = (int32_t)one_of(9), turn = (int32_t)one_of(nodes), but = (int32_t)one_of(nodes);
		const auto will_do = [&](int32_t y) { return y % 3 != but % 3; };
		int32_t most = NONE;
		std::pair<std::tuple<int, int32_t, int32_t>, int32_t> holder{ { 2, 0, 0 }, -1 };
		std::pair<std::pair<int32_t, int32_t>, int32_t> nearest{ { INT32_MIN, 0 }, -1 };
		for (int32_t y = 0; y < nodes; y++) {
			const auto &[of, to] = at[(size_t)y];
			if (of != g)
				continue;
			most = std::max(most, to);
			if (will_do(y) && to >= step)	// (round: those before the turn, of as far as the step, are last)
				holder = std::min(holder, { { to == step && y < turn, to, y }, y });
			if (will_do(y) && to < step)
				nearest = std::max(nearest, { { to, y }, y });
		}
		CHECK(far.most(g) == most && far.holder(g, step, turn, will_do) == holder.second && far.nearest(g, step, will_do) == nearest.second,
		      std::format("after {} changes", k));
	}
	CHECK(far.most(-1) == NONE && far.nearest(-1, 3, [](int32_t) { return true; }) == -1);
}

// Of more nodes that may hold a value than are looked at for it (Holders::near_most), those looked at are the ones from the
// asker's own turn on, and how many of a whole's holders answer is counted among those same ones: of the fifty nodes the
// layout has store a shard, three near node 1 and four that are not
TEST(holders_storing_counts_those_it_would_ask)
{
	World w(100);	// shard 1: the odd nodes
	const Name unit = weights_name(1, 0);
	const std::vector<int32_t> near = At(w, 210).holders.near(Want{ unit });
	const std::set<int32_t> asked(near.begin(), near.end());
	CHECK(asked.size() + 1 >= (size_t)Holders::near_most && asked.size() < 49, std::to_string(asked.size()));
	int in = 0, out = 0;
	for (int32_t x = 3; x < 100; x += 2)
		if (int &n = asked.count(x) ? in : out; n < (asked.count(x) ? 3 : 4)) {
			w.says(x, 1, 2, 150, 200);
			n++;
		}
	CHECK(in == 3 && out == 4 && At(w, 210).holders.storing(unit, 210) == 3);
}

// The first time every node heard is looked at; after, those of which what is heard is other, and no other. The
// farthest log of its own stage is what its own is filled by
TEST(holders_keep_how_far_the_others_are)
{
	World w;	// nodes 0 and 2 on shard 0 (stage 0), 1 and 3 on shard 1 (stage 1); node 1 asks
	Residence res(w.env);
	res.moves_to(1);
	Holders holders(w.env, verify_on, w.peers.ev, w.peers.placement, res);
	holders.of(&w.request);
	CHECK(holders.log_heard() == NONE && holders.request_said() == -1);
	w.log_to = 5;
	w.says(3, 1, 4, 150, 200);
	w.log_to = 9;
	w.says(2, 0, 6, 150, 200);
	holders.hear({}, 300);	// (it begins: none named, all looked at)
	CHECK(holders.log_heard() == 5 && holders.far().most(0) == 9 && holders.far() == w.far(300));
	// node 3 says more, node 2 too: only the one named is looked at again
	w.log_to = 7;
	w.says(3, 1, 3, 350, 400);
	w.log_to = 11;
	w.says(2, 0, 6, 350, 400);
	Holders partly(w.env, verify_off, w.peers.ev, w.peers.placement, res);
	partly.of(&w.request);
	partly.hear({}, 300);
	w.log_to = 13;
	w.says(2, 0, 6, 450, 480);
	CHECK(partly.hear({ 3 }, 500) == std::vector<int32_t>{ 3 } && partly.log_heard() == 7 && partly.far().most(0) == 11);
	holders.hear({ 2, 3 }, 500);
	CHECK(holders.log_heard() == 7 && holders.far().most(0) == 13 && holders.far() == w.far(500));
	// on no shard: no log of a stage of its own. Of another request, or none: nothing is kept
	res.moves_to(-1);
	CHECK(holders.log_heard() == NONE);
	res.moves_to(1);
	Datagram d;
	d.from = 3;
	d.stamp = Stamp{ life_of(3), 600 };
	d.echo = Stamp{ w.peers.ev.life, 590 };
	d.self.shard = 1;
	d.section.request = w.request;
	d.section.rec.prompt = true;
	w.hear(d, 600);
	holders.hear({ 3 }, 600);
	CHECK(holders.request_said() == 3);
	holders.of(nullptr);
	CHECK(holders.log_heard() == NONE && holders.request_said() == -1);
}

// Nodes come to a stage from another ask its nodes for the same (the stage's tables, a shard's weights), each from a
// place of its own on: where the list of the shard it came to would have it, past the nodes whose home the shard is. Nodes
// 1, 3, 5 and 7, of stage 1, on shard 0 of eight nodes: each by its own tables, which have itself at its home and the
// three others as they said
TEST(holders_come_from_another_stage_each_has_a_turn_of_its_own)
{
	const World w(8);
	const std::vector<int32_t> come{ 1, 3, 5, 7 };
	std::vector<uint32_t> turns;
	for (int32_t x : come) {
		const Env env(x, w.layout, w.terms, w.times, 0);
		std::vector<int32_t> changed;
		Peers peers(env, changed);
		for (int32_t y : come)
			if (y != x)
				says(peers, w.request, EMPTY, y, 0, 2, 150, 200);
		Residence res(env);
		res.moves_to(0);
		const Holders holders(env, verify_off, peers.ev, peers.placement, res);
		turns.push_back(holders.turn(Want{ tables_name(0, 0) }));
		CHECK(holders.turn(Want{ tables_name(0, 2) }) == turns.back() + 2);	// (the ranges of one whole, on from it)
	}
	CHECK(turns == (std::vector<uint32_t>{ 4, 5, 6, 7 }), std::format("{} {} {} {}", turns[0], turns[1], turns[2], turns[3]));
}
