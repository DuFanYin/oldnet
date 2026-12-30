// Tests of how long a recovery may take (planning/recovery_bound.h). The expected values are worked out by hand.
#include "planning/recovery_bound.h"

#include <cmath>

#include "common/numbers.h"
#include "tests/check.h"
#include "tests/planning/harness.h"

using namespace planning;
using namespace protocol;

namespace {

bool is_near(double a, double b) { return std::fabs(a - b) <= 1e-9; }

}  // namespace

// tests/experiments/record/test_verdict.py holds the copy of this sum that judges a run by its record to these cases.
TEST(recovery_bound_allows_a_time_by_what_was_lost)
{
	const RecoveryBound recovery{ .detect_s = 24,
		.pull_and_write_s = 17,
		.max_pulls = 5,
		.load_s = 15,
		.chunk_s = 3,
		.token_s = 2,
		.stages = 3 };
	const RequestSteps steps(20, 8, 40);  // the prompt has steps 0 to 2, and the last step is 41
	CHECK_EQ(recovery.longest_s(steps, 10, 0, 0), 24 + 15 + 2 + 2 * 2);
	CHECK_EQ(recovery.longest_s(steps, 10, 10, 0), 24 + 15 + 3 * 3 + 8 * 2 + 2 * 2);
	CHECK_EQ(recovery.longest_s(steps, 10, 0, 2), recovery.longest_s(steps, 10, 0, 0) + 34);
	CHECK_EQ(recovery.longest_s(steps, 10, 0, 9), recovery.longest_s(steps, 10, 0, 0) + 85);
	CHECK_EQ(recovery.longest_s(steps, 42, 0, 0), recovery.longest_s(steps, 41, 0, 0));  // only a token on its way
}

// 22 nodes on 9 shards are 3 a shard, rounded up; a node stores 3 shards, so 8 pulls at once at the most.
TEST(recovery_bound_follows_from_the_conditions_and_the_numbers_chosen)
{
	Conditions conditions;
	conditions.N = 22, conditions.G = 3, conditions.P = 3;
	conditions.load_s = 2, conditions.longest_pull_s = 9;
	// in seconds: the failure timeout, the refresh interval, the gossip interval
	const Chosen chosen{ 4, 1, 0.25 };
	const RecoveryBound recovery = recovery_bound(
		conditions, chosen, 3, { .lost_share = 0.1, .range_retries_s = 0.5, .token_s = 0.3, .chunk_s = 0.7 });
	// the timeout, and twice the time a word spreads among 22 nodes
	const double spread_s =
		(std::log(22.0) / std::log(3.0) + std::log(std::log(22.0))) * (0.25 + conditions.one_way_delay_s);
	CHECK(is_near(recovery.detect_s, 4 + 2 * spread_s), std::format("{}", recovery.detect_s));
	CHECK(is_near(recovery.pull_and_write_s, 9 / 0.9 + 0.5 + 2), std::format("{}", recovery.pull_and_write_s));
	CHECK_EQ(recovery.max_pulls, 3 * 3 - 1);
	CHECK_EQ(recovery.load_s, 2 * 2);
	CHECK(recovery.token_s == 0.3 && recovery.chunk_s == 0.7 && recovery.stages == 3);
}

// A plan knows of its model only the demands: a step is taken to be sent again to each node of the next shard, and a
// range's pieces to be lost as often as the link loses datagrams.
TEST(recovery_bound_of_a_plan_takes_each_cost_too_long_rather_than_too_short)
{
	const Layout layout = make_block_layout(2, 2, 8, 2);
	Settings settings;
	settings.range_kb = 1;
	settings.one_way_delay_ms = 40;  // a value is asked for again 2 x 40 + 20 ms after
	settings.tick_ms = 20;
	settings.loss = 0.02;
	device::DeviceSpec device;
	device.memory_gbs = 1e-6;
	const device::NetworkSpec network;
	const Demands demands = demands_of(make_made_up_data(4, 7), layout, { 0, 2, 4 }, device.memory_gbs);
	const Conditions conditions = planning::conditions(demands, layout, network, settings, device::Devices(device));
	const RecoveryCosts costs = plan_recovery_costs(demands, conditions, settings);
	uint64_t weights_bytes = 0;
	for (const ModelShape::StageShape &stage_shape : demands.shape.stages)
		weights_bytes = std::max(weights_bytes, stage_shape.weights_bytes);
	CHECK_EQ(costs.lost_share, 0.02);
	// The 56 bytes are one range, a sixteenth of a piece: 0.00125 pieces lost on average, 0.0013008 rounds, 0.1 s
	// apart
	CHECK(weights_bytes == 56 && is_near(costs.range_retries_s, 0.00013007589),
		std::format("{} for {} bytes", costs.range_retries_s, weights_bytes));
	settings.loss = 0;
	const Conditions lossless = planning::conditions(demands, layout, network, settings, device::Devices(device));
	CHECK_EQ(plan_recovery_costs(demands, lossless, settings).range_retries_s, 0);
	// 8 nodes on 4 shards: 2 a shard
	CHECK(is_near(costs.token_s, 2 * conditions.step_s) && is_near(costs.chunk_s, 2 * conditions.chunk_step_s));
	CHECK(conditions.chunk_step_s > conditions.step_s,
		std::format("a chunk {} s, a token {} s", conditions.chunk_step_s, conditions.step_s));
}
