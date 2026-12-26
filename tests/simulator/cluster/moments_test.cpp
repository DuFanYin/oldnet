// Tests of the moments a fault can be aimed at (simulator/cluster/moments.h): the decisions seen are those the nodes count,
// by the node that made each.
#include <algorithm>
#include <format>
#include <vector>

#include "tests/simulator/cluster/moment_runs.h"

using namespace protocol;

namespace simulator {

TEST(moments_of_a_shard_lost)
{
	Run r(shard_lost);
	r.until(80);
	const Node::Counts c = r.sim->counts();
	CHECK(r.sim->requester_of(1)->done() && c.moves == 1);
	CHECK(r.of("after-begin").size() == 1 && r.of("after-token").size() == 20 &&
	      r.of("after-done").size() == 1);
	// the node that goes to shard 4 leaves its own (it may: a lower node of its shard said it is on it). It is of
	// shard 4's stage: it replays that stage's log and goes on, and no other node does
	const std::vector<Seen> left = r.of("after-leave"), back = r.of("after-replay");
	CHECK(left.size() == 1 && left[0].m.shard >= 0 && left[0].m.shard != 4 && left[0].m.needs == 4);
	CHECK(back.size() == 1 && back[0].m.node == left[0].m.node && back[0].m.shard == 4 && back[0].t > left[0].t);
}

// Two requests of one number, each computed by its half: once the halves hear each other, the nodes of the one go to the
// other's request, which is the first by its requester; seen once
TEST(moments_of_two_halves)
{
	Run r(two_halves);
	r.until(9);
	CHECK(r.of("after-begin").size() == 2 && r.of("after-evict").empty());
	r.until(20);
	const std::vector<Seen> begun = r.of("after-begin"), put_off = r.of("after-evict");
	CHECK(begun.size() == 2 && begun[0].m.node % 2 != begun[1].m.node % 2);
	CHECK(put_off.size() == 1 && put_off[0].m.node % 2 == 1 && put_off[0].t > s_ns(10));
}

}	// namespace simulator
