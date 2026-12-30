#include "planning/numbers.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <print>

#include "common/numbers.h"
#include "device/network.h"
#include "protocol/base/settings.h"
#include "protocol/exchange/reads_for_peers.h"

namespace planning {

double gossip_spread_s(int node_count, double gossip_interval_s, double one_way_delay_s)
{
	const double count = std::max(node_count, 3);
	return (std::log(count) / std::log(3.0) + std::log(std::log(count))) * (gossip_interval_s + one_way_delay_s);
}

double weights_pull_s(
	double bytes, double range_bytes, double range_read_s, const Conditions &conditions, double scan_late_s)
{
	const double range = std::min(bytes, range_bytes);
	if (range <= 0)
		return 0;
	const double sent_s = pull_s(range, conditions.up_mbit);
	const double retry_interval_s = 2 * conditions.one_way_delay_s + conditions.tick_s;
	const double held_s =
		protocol::ReadsForPeers::range_held_s(range_read_s, sent_s, retry_interval_s, conditions.tick_s);
	const double late_held_s = conditions.tick_s > 0 ? held_s * (1 + scan_late_s / conditions.tick_s) : held_s;
	const double range_s =
		std::max({ sent_s, range_read_s, late_held_s / protocol::ReadsForPeers::values_per_priority });
	return bytes / range * range_s;
}

double rounds_asked_again(double losses, double lost_share)
{
	const double unanswered = unanswered_share(lost_share);
	if (unanswered >= 1)
		return losses > 0 ? std::numeric_limits<double>::infinity() : 0;
	constexpr double negligible = 1e-12;
	double rounds = 0;
	for (double missing = losses; missing > negligible; missing *= unanswered)
		rounds += 1 - std::exp(-missing);
	return rounds;
}

Chosen chosen_in(const protocol::Settings &settings)
{
	return { settings.failure_timeout_ms / 1e3, settings.refresh_interval_ms / 1e3,
		settings.gossip_interval_ms / 1e3, settings.snapshot_every };
}

// in ms, rounded up to a whole number, as a timeout is set
static double whole_ms(double seconds) { return std::ceil(seconds * 1e3 - 1e-6); }

Numbers numbers(const Conditions &conditions, const Chosen &chosen)
{
	Numbers result;
	const double failure_timeout_s = chosen.timeout_s, refresh_interval_s = chosen.refresh_interval_s;
	// An answer has come by a round trip and a tick. A node that left three asks unanswered (sent at 0, 1 and
	// 3 retry intervals) is unresponsive from the fourth on, and no value is asked of it.
	const double retry_interval_s = 2 * conditions.one_way_delay_s + conditions.tick_s;
	result.retry_interval_s = retry_interval_s;
	// The least: a node that heard nothing for a refresh interval and four retry intervals stops judging the others
	// until it hears again. The most: to wait for a silent node longer than its replacement takes is a loss,
	// whatever the silence turns out to be.
	result.gossip_spread_s = gossip_spread_s(conditions.N, chosen.gossip_interval_s, conditions.one_way_delay_s);
	result.timeout_s.min = result.gossip_spread_s +
		std::max(result.gossip_spread_s / 2, refresh_interval_s + 4 * retry_interval_s);
	const double replaced_s = conditions.one_way_delay_s + conditions.tick_s + conditions.load_s;
	result.timeout_s.max = std::max(replaced_s, whole_ms(result.timeout_s.min) / 1e3);
	result.outage_s = std::max(failure_timeout_s - result.gossip_spread_s, 0.0);
	// A kept ask is kept for three refresh intervals, whatever the timeout, so it sets no bound here. A longer
	// interval makes everything that goes by it later.
	result.refresh_interval_s = { retry_interval_s,
		std::max(retry_interval_s, failure_timeout_s - result.gossip_spread_s - 4 * retry_interval_s) };
	// How old the last news of a node is when it fails. News is as old as the stamp it echoes, which was sent one
	// way earlier. Then there is the gap between two words of the node: it answers each other node of its stage
	// once a refresh interval, and gossips twice a gossip interval. Those who judge the node mostly have the news
	// from another node's liveness ages: one way more, and half a unit, as ages are rounded up.
	result.last_news_age_s = 2 * conditions.one_way_delay_s +
		1 / (std::max(conditions.P - 1, 0) / refresh_interval_s + 2 / chosen.gossip_interval_s) +
		static_cast<double>(protocol::age_unit.ns()) / 2e9;
	// From the fault to the next token. Every node takes the lost node as failed one timeout after its last news.
	// The replacement moves at its next gossip interval, half of one later on average. It loads the shard. Then the
	// step that the fault interrupted goes through every stage.
	result.find_s = failure_timeout_s - result.last_news_age_s + chosen.gossip_interval_s / 2;
	result.min_pause_s = result.find_s + conditions.load_s + conditions.G * conditions.step_s;
	result.pull_s = conditions.pull_s;
	// A token goes through every stage.
	const double spare_s = conditions.G * conditions.step_s - conditions.step_uplink_s -
		conditions.copied_shards * conditions.partial_sum_s - conditions.copied_stages * conditions.kept_log_s;
	const double snapshots_s = conditions.copied_shards * conditions.snapshot_s;
	result.least_snapshot_every = snapshots_s == 0 ? 0
		: spare_s > 0                          ? std::ceil(snapshots_s / spare_s)
						       : std::numeric_limits<double>::infinity();
	// Per piece of a group, a parity saves the repair of a lost piece (loss times the time a repair takes). It
	// costs one more piece on the link.
	protocol::Timing timing;
	timing.tick_interval = common::Duration::from_ns(static_cast<uint64_t>(std::llround(conditions.tick_s * 1e9)));
	const protocol::Link link{ .one_way_delay = common::Duration::from_ns(
					   static_cast<uint64_t>(std::llround(conditions.one_way_delay_s * 1e9))),
		.up_mbit = conditions.up_mbit,
		.loss = conditions.loss };
	result.parity_group = timing.max_parity_group(link);
	const double piece_s =
		common::ns_to_s(timing.transmit_time(link, device::min_mtu - device::ip_udp_header_bytes).ns());
	const double repair_ns = static_cast<double>((timing.retry_interval(link) + 2 * link.one_way_delay).ns());
	result.parity_from = conditions.loss > 0 ? piece_s / (conditions.loss * repair_ns / 1e9) : 1e9;

	// the verdict
	if (failure_timeout_s < result.timeout_s.min - 1e-9)
		result.broken_premises.push_back({ "failure_timeout_ms",
			std::format(
				"a timeout of {:.0f} ms is less than the {:.0f} ms that leave {:.0f} ms (a half again, or as long as a node "
				"may hear nothing before it judges anew) above the oldest word a node has of one that is there, {:.0f} "
				"ms old: a node alive is taken as failed",
				failure_timeout_s * 1e3, result.timeout_s.min * 1e3,
				(result.timeout_s.min - result.gossip_spread_s) * 1e3, result.gossip_spread_s * 1e3) });
	else if (failure_timeout_s > result.timeout_s.max + 1e-9)
		result.costs.push_back({ "failure_timeout_ms",
			std::format("a timeout of {:.0f} ms is more than the {:.0f} ms a node's replacement takes",
				failure_timeout_s * 1e3, replaced_s * 1e3) });
	if (refresh_interval_s < result.refresh_interval_s.min - 1e-9)
		result.broken_premises.push_back({ "refresh_interval_ms",
			std::format("a refresh interval of {:.0f} ms is less than the {:.0f} ms an answer takes",
				refresh_interval_s * 1e3, retry_interval_s * 1e3) });
	// The same premise as the timeout's least, for the refresh interval: a longer one leaves the oldest news of a
	// live node older than the timeout.
	else if (refresh_interval_s > result.refresh_interval_s.max + 1e-9)
		result.broken_premises.push_back({ "refresh_interval_ms",
			std::format(
				"a refresh interval of {:.0f} ms is more than the {:.0f} ms that leave the oldest word a node has of one "
				"that is there, {:.0f} ms old, within the timeout with a node that heard nothing that long and 4 A: a "
				"node alive is taken as failed",
				refresh_interval_s * 1e3, result.refresh_interval_s.max * 1e3,
				result.gossip_spread_s * 1e3) });
	if (chosen.snapshot_every > 0 && chosen.snapshot_every < result.least_snapshot_every)
		result.costs.push_back({ "snapshot_every",
			std::format(
				"a snapshot every {} steps is more than an uplink sends: of the {} other shards that a node stores, "
				"it gets them late or not at all with fewer than {} steps between them",
				chosen.snapshot_every, conditions.copied_shards, result.least_snapshot_every) });
	return result;
}

protocol::Settings run_settings(protocol::Settings given, bool is_timeout_set, const Conditions &conditions)
{
	if (!is_timeout_set)
		given.failure_timeout_ms = std::max(
			given.failure_timeout_ms, whole_ms(numbers(conditions, chosen_in(given)).timeout_s.min));
	return given;
}

std::string Numbers::figures(const Chosen &chosen) const
{
	return std::format(
		"F_ms {:.0f} F_least_ms {:.0f} F_most_ms {:.0f} A_ms {:.0f} outage_s {:.2f} told_s {:.2f} "
		"T_ms {:.0f} T_least_ms {:.0f} T_most_ms {:.0f} find_s {:.2f} pause_least_s {:.1f} pull_more_s {:.1f} parity_run {} "
		"parity_from {:.1f}",
		chosen.timeout_s * 1e3, timeout_s.min * 1e3, timeout_s.max * 1e3, retry_interval_s * 1e3, outage_s,
		gossip_spread_s, chosen.refresh_interval_s * 1e3, refresh_interval_s.min * 1e3,
		refresh_interval_s.max * 1e3, find_s, min_pause_s, pull_s, parity_group, parity_from);
}

void Numbers::print(FILE *file, const Chosen &chosen) const
{
	std::println(file,
		"numbers: failure_timeout_ms {:.0f}, of {:.0f} to {:.0f} (at the least the oldest word of a node that is there, and what may be added "
		"to it; at the most a replacement)",
		chosen.timeout_s * 1e3, timeout_s.min * 1e3, timeout_s.max * 1e3);
	std::println(file,
		"numbers:   so a node cut off or stopped for {:.2f} s is taken as failed by none (the oldest word of one that is there is {:.2f} s old)",
		outage_s, gossip_spread_s);
	std::println(file, "numbers: refresh_interval_ms {:.0f}, of {:.0f} to {:.0f}", chosen.refresh_interval_s * 1e3,
		refresh_interval_s.min * 1e3, refresh_interval_s.max * 1e3);
	std::println(file,
		"numbers:   so a shard lost is found in {:.2f} s on average, and the request pauses {:.1f} s at least from the fault to its next "
		"token (and as long as its steps so far take to replay), {:.1f} s more where the replacement's storage does not hold the shard",
		find_s, min_pause_s, pull_s);
	if (chosen.snapshot_every > 0)
		std::println(file,
			"numbers: snapshot_every {}, of {} at the least (in fewer steps an uplink does not send what the others pull of a node)",
			chosen.snapshot_every, least_snapshot_every);
	std::println(file,
		"numbers: a parity for every {} pieces at most, none worth it for a run of fewer than {:.1f}",
		parity_group, parity_from);
	for (const Out &out : broken_premises)
		std::println(file, "numbers: OUT of its range, and a premise of the rules fails: {}", out.why);
	for (const Out &out : costs)
		std::println(file, "numbers: out of its range, at a cost: {}", out.why);
}

}  // namespace planning
