#include "simulator/run/roster_convergence.h"

#include <algorithm>
#include <format>
#include <print>

#include "common/numbers.h"
#include "common/time.h"

using namespace protocol;

namespace simulator {

void RosterConvergence::UnsettledSpans::sample(bool is_unsettled, Time now)
{
	if (is_unsettled && !is_open_)
		spans_.emplace_back(now, Duration{});
	if (is_open_) {
		auto &[from, lasted] = spans_.back();
		lasted = now - from;
	}
	is_open_ = is_unsettled;
}

std::string RosterConvergence::UnsettledSpans::describe() const
{
	Duration longest;
	std::string each;
	for (const auto &[from, lasted] : spans_) {
		longest = std::max(longest, lasted);
		each += std::format(" {:.3f}+{:.3f}", common::ns_to_s(from.ns()), common::ns_to_s(lasted.ns()));
	}
	return std::format("{} spans, the longest {:.3f} s; each from when, for how long (s):{}{}", spans_.size(),
		common::ns_to_s(longest.ns()), each, is_open_ ? " (the last not over)" : "");
}

void RosterConvergence::sample(const SimulatedCluster &cluster)
{
	const Layout &layout = cluster.env.layout;
	const auto process_of = [&](int node) -> const Node & { return *cluster.nodes[node].device.node; };
	std::vector<int> running_nodes;
	for (int node = 0; node < layout.N; node++)
		if (cluster.is_running(node) && !cluster.network.is_cut_off(node))
			running_nodes.push_back(node);
	bool is_any_placement_wrong = false;
	bool do_rosters_differ = false;
	for (int node : running_nodes) {
		const int32_t shard = process_of(node).node_record().shard;
		const int32_t guest_on = shard == layout.home_shard(node) ? no_shard : shard;
		for (int other : running_nodes)
			if (other != node &&
				process_of(other).membership().placement().guest_shard_of(node) != guest_on)
				is_any_placement_wrong = true;
		if (process_of(node).membership().roster().digest() !=
			process_of(running_nodes.front()).membership().roster().digest())
			do_rosters_differ = true;
	}
	unknown_placement_spans_.sample(is_any_placement_wrong, cluster.env.queue.now);
	unequal_roster_spans_.sample(do_rosters_differ, cluster.env.queue.now);
}

void RosterConvergence::print() const
{
	std::println("roster-convergence: a node not taken to be where it is by every other, {}",
		unknown_placement_spans_.describe());
	std::println("roster-convergence: the rosters not all the same, {}", unequal_roster_spans_.describe());
}

}  // namespace simulator
