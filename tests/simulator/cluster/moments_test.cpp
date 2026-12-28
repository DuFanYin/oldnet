// Tests of the moments that a fault can be aimed at (simulator/cluster/moments.h): they are the decisions that the
// nodes count, each with the node that made it.
#include <format>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "tests/simulator/cluster/moment_runs.h"

using namespace protocol;

namespace simulator {

TEST(moments_match_the_decisions_after_a_shard_is_lost)
{
	Run run(shard_lost);
	run.until(80);
	CHECK(run.sim->process_of_request(1)->has_all_tokens());
	CHECK(run.sim->counts().moves == 1);
	CHECK(run.of("after-begin").size() == 1);
	CHECK(run.of("after-token").size() == 20);
	CHECK(run.of("after-done").size() == 1);
	// One node leaves its shard for shard 4. It may, because its shard keeps a node with a lower number. It comes
	// from the stage of shard 4, so it replays that stage's log and goes on. No other node replays.
	const std::vector<Seen> left = run.of("after-leave");
	CHECK(left.size() == 1);
	CHECK(left[0].moment.shard != no_shard);
	CHECK(left[0].moment.shard != 4);
	CHECK(left[0].moment.shard_to_read == 4);
	const std::vector<Seen> back = run.of("after-replay");
	CHECK(back.size() == 1);
	CHECK(back[0].moment.node == left[0].moment.node);
	CHECK(back[0].moment.shard == 4);
	CHECK(back[0].at > left[0].at);
}

// Two requests with the same number, each computed by one half of the nodes. Once the halves hear each other, the nodes
// of one half go to the other half's request, which comes first by its requester. This is seen once.
TEST(moments_see_one_request_put_off_when_two_halves_meet)
{
	Run run(two_halves);
	run.until(9);
	CHECK(run.of("after-begin").size() == 2);
	CHECK(run.of("after-evict").empty());
	run.until(20);
	const std::vector<Seen> begun = run.of("after-begin");
	CHECK(begun.size() == 2);
	CHECK(begun[0].moment.node % 2 != begun[1].moment.node % 2);
	const std::vector<Seen> put_off = run.of("after-evict");
	CHECK(put_off.size() == 1);
	CHECK(put_off[0].moment.node % 2 == 1);
	CHECK(put_off[0].at > s_to_ns(10));
}

// The moments that come at a node name it, and those that come at a requester name none.
TEST(moments_name_a_node_only_where_a_node_decides)
{
	std::set<DecisionPoint> of_a_node, of_a_requester;
	for (const std::vector<std::string> *args : { &shard_lost, &two_halves }) {
		Run run(*args);
		run.until(80);
		for (const Seen &seen : run.seen) {
			const DecisionPoint point{ .decision = seen.moment.decision, .is_made = seen.moment.is_made };
			CHECK(point.is_of_a_node() == (seen.moment.node != no_node), seen.moment.str());
			(point.is_of_a_node() ? of_a_node : of_a_requester).insert(point);
		}
	}
	CHECK(of_a_node.size() == 4, std::format("{}", of_a_node.size()));
	CHECK(of_a_requester.size() == 4, std::format("{}", of_a_requester.size()));
}

// Every decision has an `after`; two of them also have a `before`. No other name is valid.
TEST(moments_parse_only_the_names_of_decisions)
{
	const std::vector<std::pair<std::string, DecisionPoint>> named = {
		{ "before-begin", { Decision::begin, false } },
		{ "after-begin", { Decision::begin, true } },
		{ "after-evict", { Decision::put_off, true } },
		{ "after-replay", { Decision::replay, true } },
		{ "after-leave", { Decision::leave, true } },
		{ "before-done", { Decision::done, false } },
		{ "after-done", { Decision::done, true } },
		{ "after-token", { Decision::token, true } },
	};
	for (const auto &[name, point] : named)
		CHECK(Moment::parse_moment_name(name) == point, name);
	// These cannot be seen from outside before they are made.
	for (const std::string name : { "before-leave", "before-evict", "before-replay", "before-token" })
		CHECK(!Moment::parse_moment_name(name), name);
	for (const std::string name : { "during-leave", "leave", "after-", "after", "", "after-leaves" })
		CHECK(!Moment::parse_moment_name(name), name);
}

// Every token that a requester gets is a moment, even if several come at once. The last token and the one before it are
// also moments of `done`.
TEST(moments_come_for_every_token_and_for_the_end_of_a_request)
{
	const auto seen = [](std::vector<size_t> had, size_t all) {
		Moments moments;
		std::vector<std::string> names;
		moments.on_every_moment = [&](const Moment &moment) {
			names.push_back(moment.str().substr(0, moment.str().find(':')));
		};
		for (size_t i = 1; i < had.size(); i++)
			moments.record_tokens(had[i - 1], had[i], all);
		return names;
	};
	CHECK(seen({ 0, 1, 1, 2 }, 5) == (std::vector<std::string>{ "after-token", "after-token" }));
	CHECK(seen({ 2, 3 }, 4) == (std::vector<std::string>{ "after-token", "before-done" }));
	CHECK(seen({ 3, 4 }, 4) == (std::vector<std::string>{ "after-token", "after-done" }));
	CHECK(seen({ 2, 4 }, 4) ==
		(std::vector<std::string>{ "after-token", "after-token", "before-done", "after-done" }));
}

}  // namespace simulator
