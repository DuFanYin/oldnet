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
	CHECK(r.sim->requester_of(1)->done() && c.recomputations == 0 && c.moves == 1);
	CHECK(r.of("after-admit").size() == c.admissions && r.of("after-take-over").size() == c.take_overs &&
	      r.of("after-checkpoint").size() == c.checkpoints_completed && r.of("after-token").size() == 20 && r.of("after-done").size() == 1);
	// the node sent to shard 4 leaves its own, as it is told (it may: a lower node of its shard answered). It is of
	// shard 4's stage: it replays that stage's log and goes on. No node says it is stuck, the coordinator has no shard
	// stalled to ask about, and no attempt begins for any node to follow
	const std::vector<Seen> told = r.of("before-leave"), left = r.of("after-leave");
	CHECK(told.size() == 1 && left.size() == 1 && told[0].m.node == left[0].m.node && told[0].m.shard == left[0].m.shard && left[0].m.needs == 4 &&
	      told[0].t == left[0].t);
	CHECK(r.of("after-stuck").empty() && r.of("before-recompute").empty() && r.of("after-recompute").empty() && r.of("after-follow").empty());
}

TEST(moments_of_two_coordinators)
{
	Run r(coordinator_stopped);
	r.until(24);
	const std::vector<Seen> lost = r.of("before-take-over"), took = r.of("after-take-over"), down = r.of("after-step-down");
	CHECK(took.size() == 2 && took[0].m.node == 21 && took[1].m.node == 20 && took[1].t > s_ns(14) && took[1].t < s_ns(20));
	CHECK(std::any_of(lost.begin(), lost.end(), [&](const Seen &s) { return s.m.node == 20 && s.t > s_ns(10) && s.t <= took[1].t; }));
	CHECK(down.size() == 1 && down[0].m.node == 20 && down[0].t > s_ns(20));
	// what the first coordinator decided the second says too: seen once
	CHECK(r.of("after-admit").size() == 1);
}

}	// namespace simulator
