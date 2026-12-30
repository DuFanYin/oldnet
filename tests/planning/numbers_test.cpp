// Tests of the ranges that the conditions leave the chosen numbers, of what follows from the numbers, and of the
// verdict (planning/numbers.h). The expected values are worked out by hand.
#include <algorithm>
#include <cmath>

#include "planning/numbers.h"
#include "protocol/exchange/reads_for_peers.h"
#include "tests/check.h"

using namespace planning;

namespace {

bool is_near(double a, double b, double within = 1e-6) { return std::fabs(a - b) <= within; }

// 20 stages of 16 shards, one node a shard. The link is the default: 24 ms one way, 20 Mbit/s up, one datagram in a
// thousand lost.
Conditions study_conditions()
{
	Conditions conditions;
	conditions.N = 320;
	conditions.G = 20;
	conditions.P = 16;
	conditions.load_s = 5.3;
	conditions.pull_s = 53.4;
	conditions.step_s = 0.35;
	return conditions;
}

// in seconds: the failure timeout, the refresh interval, the gossip interval
const Chosen chosen{ 4, 1, 0.25 };

bool is_listed(const std::vector<Numbers::Out> &listed, const char *setting)
{
	return std::any_of(
		listed.begin(), listed.end(), [&](const Numbers::Out &out) { return out.setting == setting; });
}

// What a run's failure timeout is, by default 4000 ms, with these intervals and no timeout set by hand.
double timeout_ms_with(const Conditions &conditions, double refresh_interval_ms, double gossip_interval_ms)
{
	protocol::Settings settings;
	settings.refresh_interval_ms = refresh_interval_ms;
	settings.gossip_interval_ms = gossip_interval_ms;
	return run_settings(settings, false, conditions).failure_timeout_ms;
}

}  // namespace

// A node holds three ranges at a time. Read at once and sent within a tick, a range is held for two retry intervals
// and a tick, and let go at the next scan: with no delay, 4 ticks after its read began. On a slow link the uplink sets
// the pace, on a slow storage the read does.
// Nothing lost, nothing asked for again. Losses that are never lost twice take one round if there is any: 1 -
// e^-losses. A range of 512 KB is 585 pieces: with one in a thousand lost, 0.585 are on average, and it takes 0.444
// rounds.
TEST(rounds_asked_again_are_the_mean_of_the_most_that_a_lost_piece_takes)
{
	CHECK_EQ(rounds_asked_again(0, 0.5), 0);
	CHECK(is_near(rounds_asked_again(2, 0), 1 - std::exp(-2.0), 1e-12));
	CHECK(is_near(rounds_asked_again(512 * 1024 / 896.0 * 0.001, 0.001), 0.444145, 1e-6));
	// Half of the asks unanswered: after k rounds, ln 2 / 2^k pieces are missing on average.
	double rounds = 0;
	for (int k = 0; k < 60; k++)
		rounds += 1 - std::pow(0.5, std::pow(0.5, k));
	CHECK(is_near(rounds_asked_again(std::log(2.0), 1 - std::sqrt(0.5)), rounds, 1e-9));
	CHECK(rounds_asked_again(30, 0.05) > rounds_asked_again(3, 0.05));
}

TEST(weights_are_pulled_no_faster_than_the_provider_lets_go_of_ranges)
{
	const double tick_s = 0.025, range = 512 * 1024, bytes = 10260 * range;
	Conditions fast_link;
	fast_link.up_mbit = 700, fast_link.one_way_delay_s = 0, fast_link.tick_s = tick_s;
	Conditions slow_link = fast_link;
	slow_link.up_mbit = 20, slow_link.one_way_delay_s = 0.024;
	CHECK(is_near(protocol::ReadsForPeers::range_held_s(0, 0.0066, tick_s, tick_s), 0.1, 1e-9));
	CHECK(is_near(weights_pull_s(bytes, range, 0, fast_link, 0), 10260 * 0.1 / 3, 1e-6));
	CHECK(is_near(weights_pull_s(bytes, range, 0.0267, slow_link, 0), pull_s(bytes, 20), 1e-6));
	CHECK(is_near(weights_pull_s(bytes, range, 0.3, fast_link, 0), 10260 * 0.3, 1e-6));
	// Each of the 4 ticks 1 ms late: 104 ms a range held, 355.68 s. Where the uplink sets the pace, nothing
	// changes.
	CHECK(is_near(weights_pull_s(bytes, range, 0, fast_link, 0.001), 10260 * 0.104 / 3, 1e-6));
	CHECK(is_near(weights_pull_s(bytes, range, 0.0267, slow_link, 0.001), pull_s(bytes, 20), 1e-6));
	CHECK(is_near(protocol::ReadsForPeers::range_held_s(0.3, 0.23, 0.073, 0), 0.3 + 0.23 + 2 * 0.073, 1e-9));
}

TEST(numbers_bound_the_failure_timeout_and_the_refresh_interval)
{
	Conditions conditions = study_conditions();
	Numbers result = numbers(conditions, chosen);
	// an answer takes a round trip and a tick; a replacement one way, a tick and the load
	CHECK(is_near(result.retry_interval_s, 0.073) && is_near(result.timeout_s.max, 5.349));
	// The oldest news of a live node is 1.919 s old, and the margin is a refresh interval and four retry
	// intervals.
	CHECK(is_near(result.gossip_spread_s, 1.919, 1e-3) &&
		is_near(result.timeout_s.min, 1.919 + 1 + 4 * 0.073, 1e-3));
	CHECK(is_near(result.refresh_interval_s.min, 0.073) &&
		is_near(result.refresh_interval_s.max, 4 - result.gossip_spread_s - 4 * 0.073));
	CHECK(result.broken_premises.empty() && result.costs.empty());
	// The least does not depend on the loss, nor on the load.
	conditions.loss = 0.02;
	conditions.load_s = 200;
	CHECK(is_near(numbers(conditions, chosen).timeout_s.min, result.timeout_s.min) &&
		is_near(timeout_ms_with(conditions, 1000, 250), 4000));
	// If a shard loads in no time, the most is the least in whole ms, so a timeout set to the least costs nothing.
	// A timeout of one ms more costs, and the message gives what a replacement takes: 149 ms.
	conditions = study_conditions();
	conditions.load_s = 0.1;
	result = numbers(conditions, chosen);
	CHECK(result.timeout_s.max >= result.timeout_s.min &&
		is_near(result.timeout_s.max, std::ceil(result.timeout_s.min * 1e3) / 1e3));
	Chosen least_timeout = chosen;
	protocol::Settings no_timeout;
	no_timeout.failure_timeout_ms = 0;
	least_timeout = chosen_in(run_settings(no_timeout, false, conditions));
	CHECK(run_settings(no_timeout, true, conditions).failure_timeout_ms == 0);
	CHECK(least_timeout.timeout_s > result.timeout_s.min && numbers(conditions, least_timeout).costs.empty() &&
		numbers(conditions, least_timeout).broken_premises.empty());
	least_timeout.timeout_s += 0.001;
	CHECK(numbers(conditions, least_timeout).costs.size() == 1 &&
		numbers(conditions, least_timeout)
				.costs[0]
				.why.find("more than the 149 ms a node's replacement takes") != std::string::npos);
	// 1600 nodes: gossip takes longer, and the least is higher
	conditions = study_conditions();
	conditions.N = 1600;
	result = numbers(conditions, chosen);
	CHECK(is_near(result.gossip_spread_s, 2.388, 1e-3) && is_near(result.timeout_s.min, 3.680, 1e-3) &&
		result.broken_premises.empty());
	// The verdict. A timeout of 3 s is below the least, and leaves no room for a refresh interval of 1 s either.
	// One of 6 s only costs. A refresh interval shorter than an answer takes fails.
	Chosen other = chosen;
	other.timeout_s = 3;
	result = numbers(conditions, other);
	CHECK(is_listed(result.broken_premises, "failure_timeout_ms") &&
		is_listed(result.broken_premises, "refresh_interval_ms") && result.broken_premises.size() == 2);
	other.timeout_s = 6;
	CHECK(is_listed(numbers(conditions, other).costs, "failure_timeout_ms") &&
		numbers(conditions, other).broken_premises.empty());
	other = chosen;
	other.refresh_interval_s = 0.05;
	CHECK(is_listed(numbers(conditions, other).broken_premises, "refresh_interval_ms"));
	// The most with 1600 nodes is 4 s - 2.388 s - four retry intervals = 1.320 s.
	CHECK(is_near(numbers(conditions, chosen).refresh_interval_s.max, 1.320, 1e-3));
	other.refresh_interval_s = 1.33;
	CHECK(is_listed(numbers(conditions, other).broken_premises, "refresh_interval_ms"));
	other.refresh_interval_s = 1.31;
	CHECK(!is_listed(numbers(conditions, other).costs, "refresh_interval_ms") &&
		!is_listed(numbers(conditions, other).broken_premises, "refresh_interval_ms"));
}

// Gossip reaches 320 nodes in 5.251 + 1.752 rounds and 1600 in 6.716 + 1.998. A round is a gossip interval and one way,
// 0.274 s. The least timeout is that time and a margin: half of it, or a refresh interval and four retry
// intervals, 1.292 s, if that is longer.
TEST(numbers_leave_a_margin_above_the_age_of_the_oldest_news)
{
	Conditions conditions = study_conditions();
	Numbers result = numbers(conditions, chosen);
	CHECK(is_near(result.gossip_spread_s, 7.003 * 0.274, 1e-3) &&
		is_near(gossip_spread_s(1600, 0.25, 0.024), 8.714 * 0.274, 1e-3));
	CHECK(is_near(result.outage_s, 4 - result.gossip_spread_s) &&
		is_near(result.timeout_s.min, result.gossip_spread_s + 1.292) && result.broken_premises.empty());
	conditions.N = 1600;
	result = numbers(conditions, chosen);
	CHECK(is_near(result.timeout_s.min, result.gossip_spread_s + 1.292) && result.broken_premises.empty());
	// Gossip half as often, with 1600 nodes: half the spread is the longer margin, and the least is 6.85 s. No
	// refresh interval fits a timeout of 4 s then.
	Chosen other = chosen;
	other.gossip_interval_s = 0.5;
	result = numbers(conditions, other);
	CHECK(result.broken_premises.size() == 2 && is_listed(result.broken_premises, "failure_timeout_ms") &&
		is_listed(result.broken_premises, "refresh_interval_ms") &&
		is_near(timeout_ms_with(conditions, 1000, 500), std::ceil(1.5e3 * result.gossip_spread_s)));
	// Refresh half as often: the refresh interval and the four retry intervals are the longer margin, and the least
	// is 4.68 s.
	CHECK(is_near(
		timeout_ms_with(conditions, 2000, 250), std::ceil(1e3 * (gossip_spread_s(1600, 0.25, 0.024) + 2.292))));
	CHECK(timeout_ms_with(conditions, 1000, 250) == 4000 &&
		gossip_spread_s(1, 0.25, 0) == gossip_spread_s(3, 0.25, 0));
}

// The pause that the loss of a shard makes. The last news of its node is 0.104 s old: two ways, a gap at 23 words a
// second, half an age unit of 25 ms. The loss is noticed a timeout after that news, and acted on half a gossip interval
// later. Then come the load, and one step through the 20 stages.
TEST(numbers_add_up_the_pause_after_the_loss_of_a_shard)
{
	const Numbers result = numbers(study_conditions(), chosen);
	CHECK(is_near(result.last_news_age_s, 0.048 + 1 / 23.0 + 0.0125) &&
		is_near(result.find_s, 4.125 - result.last_news_age_s));
	CHECK(is_near(result.min_pause_s, result.find_s + 5.3 + 7, 1e-9) && result.pull_s == 53.4);
}

// A node stores the weights of eight shards, so it pulls snapshots of seven. A token takes 20 stages of 0.35 s, 7 s. A
// snapshot takes the uplink 12 s, and a step's partial sum 0.02 s: seven of each are 84 s, and 0.14 s of every token's
// 7 s. The 84 s are sent in the 6.86 s that are left of each token, in 12.2 tokens; in 13.2 where the token's own step
// takes 0.5 s of the uplink.
TEST(numbers_say_how_many_steps_the_snapshots_take_to_be_sent)
{
	Conditions conditions = study_conditions();
	CHECK_EQ(numbers(conditions, chosen).least_snapshot_every, 0);
	conditions.copied_shards = 7;
	conditions.snapshot_s = 12;
	conditions.partial_sum_s = 0.02;
	Chosen with_snapshots = chosen;
	for (const int snapshot_every : { 12, 13 }) {
		with_snapshots.snapshot_every = snapshot_every;
		const Numbers result = numbers(conditions, with_snapshots);
		CHECK_EQ(result.least_snapshot_every, 13);
		// they come late: a cost, and nothing that a rule rests on
		CHECK(is_listed(result.costs, "snapshot_every") == (snapshot_every == 12) &&
			result.broken_premises.empty());
	}
	conditions.step_uplink_s = 0.5;
	CHECK_EQ(numbers(conditions, with_snapshots).least_snapshot_every, 14);
	// Of two more stages it keeps the logs, 0.4 s of the uplink a step each: 84 s in 5.56 s of each token, 15.1.
	conditions.copied_stages = 2;
	conditions.kept_log_s = 0.4;
	CHECK_EQ(numbers(conditions, with_snapshots).least_snapshot_every, 16);
	// the partial sums alone take the whole uplink
	conditions.partial_sum_s = 1;
	with_snapshots.snapshot_every = 1000;
	CHECK(is_listed(numbers(conditions, with_snapshots).costs, "snapshot_every"));
}

TEST(numbers_give_the_parity_group_that_costs_least)
{
	Conditions conditions = study_conditions();
	Numbers result = numbers(conditions, chosen);
	// The protocol's own group size, whatever P is: a piece takes 0.512 ms on the link and a repair 121 ms, and
	// sqrt(2 x 0.512 / (1e-6 x 121)) = 92.0.
	CHECK(result.parity_group == 91 || result.parity_group == 92);
	CHECK(is_near(result.parity_from, 0.512 / (0.001 * 121), 1e-9));
	conditions.P = 1;
	CHECK(numbers(conditions, chosen).parity_group == result.parity_group);
	conditions.loss = 0;
	CHECK(numbers(conditions, chosen).parity_group == 254);
}
