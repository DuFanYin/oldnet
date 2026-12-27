// Tests of who holds a value and who is to make it (protocol/exchange/candidates.h): a shard's weights of a node whose
// storage holds them besides the layout's, wherever it is, as its entry in the roster says; a node's counterpart of
// those that are there; a log's value of the stage's nodes; and how far the nodes' logs are (protocol/exchange/far.h).
#include <algorithm>
#include <cstdint>
#include <format>
#include <tuple>
#include <utility>
#include <vector>

#include "protocol/exchange/candidates.h"
#include "protocol/exchange/far.h"
#include "tests/check.h"
#include "tests/protocol/exchange/peers_fixture.h"

using namespace protocol;
using namespace peers_fixture;

// node 2 pulled shard 1's weights and is on shard 0 again: node 1, whose storage was emptied, asks it for them, as it says
// so itself
TEST(candidates_weights_of_who_holds_them)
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
TEST(candidates_how_many_store_a_shards_weights)
{
	World w;
	const Name n = weights_name(1, 0);
	const auto storing = [&](uint64_t now) { return protocol::storing(w.env, w.peers.ev, w.peers.placement, 1, now, n); };
	CHECK(storing(100) == 0);
	w.says(3, 1, 2, 150, 200);
	CHECK(storing(300) == 1);
	w.says(2, 0, 2, 250, 300, 1);
	CHECK(storing(400) == 2);
	w.says(2, 0, 2, 350, 400);	// it holds them no more
	CHECK(storing(500) == 1);
}

// ... and as another node, node 0, tells of it by its entry in the roster, this node never having heard it
TEST(candidates_who_stores_a_shard_is_told)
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

// A node's counterpart is of the nodes that are there (counterpart): node 1, the first of shard 1's, takes what
// stage 0 hands on of the first of shard 0's that it does not take as gone and whose entry in the roster has it on
// that shard. Node 0 not known alive for a timeout, while node 1 hears others: of node 2. Node 2 says it is on shard 1
// since: of node 4, which answers
TEST(candidates_counterpart_of_those_there)
{
	World w(8);	// shard 0: nodes 0, 2, 4, 6; shard 1: nodes 1, 3, 5, 7
	const Name n = handed_name(w.request, 0, 3);
	const auto own = [&](uint64_t now) {
		w.peers.take_changed(now);	// (who is gone is brought up as a node settles: Node::settle)
		const At at{ w, now, 1, verify_off };
		return at.counterpart(n);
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
	const At off{ w, T + 400, -1, verify_off };
	CHECK(off.counterpart(n) == -1);
}

// A value wanted to fill its stage's log (Want::peer) is asked of the stage's nodes alone: node 1, on stage 1, takes what
// stage 0 hands on of stage 0's nodes and of its own stage's for a step of its own, and of its own stage's alone for its
// log. And how far its stage's nodes say their logs are put (Far::most): none while none of them says anything of the lane;
// then the most of those that answer, whatever a node of another stage says
TEST(candidates_a_logs_value_is_of_the_stages_nodes)
{
	World w(8);	// shard 0: nodes 0, 2, 4, 6; shard 1: nodes 1, 3, 5, 7
	const Name n = handed_name(w.request, 0, 3);
	const auto at = [&](uint64_t now) {
		return At{ w, now, 1, verify_off };
	};
	Want fill{ n };
	fill.peer = true;
	CHECK(at(100).candidates(Want{ n }) == (std::vector<int32_t>{ 0, 2, 4, 6, 3, 5, 7 }));
	CHECK(at(100).candidates(fill) == (std::vector<int32_t>{ 3, 5, 7 }));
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
TEST(candidates_how_far_the_logs_are)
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
