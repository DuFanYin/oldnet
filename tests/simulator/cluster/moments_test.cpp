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
	CHECK(r.of("after-admit").size() == c.admissions && r.of("after-take-over").size() == c.take_overs && r.of("after-token").size() == 20 &&
	CHECK(r.of("after-begin").size() == 1 && r.of("after-token").size() == 20 &&
	      r.of("after-done").size() == 1);
	// the node that goes to shard 4 leaves its own (it may: a lower node of its shard said it is on it). It is of
	// shard 4's stage: it replays that stage's log and goes on, and no other node does
	const std::vector<Seen> left = r.of("after-leave"), back = r.of("after-replay");
	CHECK(left.size() == 1 && left[0].m.shard >= 0 && left[0].m.shard != 4 && left[0].m.needs == 4);
	CHECK(back.size() == 1 && back[0].m.node == left[0].m.node && back[0].m.shard == 4 && back[0].t > left[0].t);
}

	// what the first coordinator decided the second says too: seen once
	CHECK(r.of("after-admit").size() == 1);
}

}	// namespace simulator
