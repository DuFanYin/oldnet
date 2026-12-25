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
	CHECK(r.sim->requester_of(1)->done() && c.recomputations == 1 && c.moves == 1);
	CHECK(r.of("after-admit").size() == c.admissions && r.of("after-take-over").size() == c.take_overs &&
	      r.of("after-checkpoint").size() == c.checkpoints_completed && r.of("after-token").size() == 20 && r.of("after-done").size() == 1);
	// the node sent to shard 4 leaves its own, as it is told (it may: a lower node of its shard answered); it says it is
	// stuck there, the coordinator asks, and begins the attempt
	const std::vector<Seen> told = r.of("before-leave"), left = r.of("after-leave"), stuck = r.of("after-stuck");
	CHECK(told.size() == 1 && left.size() == 1 && told[0].m.node == left[0].m.node && told[0].m.shard == left[0].m.shard && left[0].m.needs == 4 &&
	      told[0].t == left[0].t);
	CHECK(!stuck.empty() && stuck[0].m.node == left[0].m.node && stuck[0].m.shard == 4);
	const std::vector<Seen> asks = r.of("before-recompute"), again = r.of("after-recompute");
	CHECK(asks.size() == 1 && again.size() == 1 && again[0].m == (Moment{ Decision::recompute, true, 21, 4, 4 }) && asks[0].m.node == 21);
	const double gap = (double)(again[0].t - asks[0].t) / 1e9;	// a poll period, as every node answers
	CHECK(gap > 0.9 && gap < 1.1, std::format("{:.3f} s from the asking to the attempt", gap));
	// every node left follows it, but the coordinator that began it no sooner than itself
	CHECK(r.of("after-follow").size() == 20 && r.of("after-follow")[0].t >= again[0].t, std::format("{} follow", r.of("after-follow").size()));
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
