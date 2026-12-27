#include "simulator/run/roster_convergence.h"

#include <algorithm>
#include <format>
#include <print>

using namespace protocol;

namespace simulator {

void RosterConvergence::Spans::sample(bool holds, uint64_t now)
{
	if (!holds && !is_open_)
		spans_.emplace_back(now, 0);
	if (is_open_) {
		auto &[from, lasted] = spans_.back();
		lasted = now - from;
	}
	is_open_ = !holds;
}

std::string RosterConvergence::Spans::describe() const
{
	uint64_t longest = 0;
	std::string each;
	for (const auto &[from, lasted] : spans_) {
		longest = std::max(longest, lasted);
		each += std::format(" {:.3f}+{:.3f}", from / 1e9, lasted / 1e9);
	}
	return std::format("{} spans, the longest {:.3f} s; each from when, for how long (s):{}{}", spans_.size(),
		longest / 1e9, each, is_open_ ? " (the last not over)" : "");
}

void RosterConvergence::sample(const SimulatedCluster &cluster)
{
	const Layout &layout = cluster.env.layout;
	const auto process_of = [&](int node) -> const Node & { return *cluster.nodes[(size_t)node].device.node; };
	std::vector<int> running_nodes;
	for (int node = 0; node < layout.N; node++)
		if (cluster.is_running(node) && !cluster.network.is_cut_off(node))
			running_nodes.push_back(node);
	bool are_places_known = true;
	bool are_rosters_same = true;
	for (int node : running_nodes) {
		const int32_t shard = process_of(node).node_record().shard;
		// The shard on which the others should have it as a guest.
		const int32_t guest_on = shard == layout.home_shard(node) ? no_shard : shard;
		for (int other : running_nodes)
			if (other != node && process_of(other).membership().placement.guest_shard_of(node) != guest_on)
				are_places_known = false;
		if (process_of(node).membership().roster.digest() !=
			process_of(running_nodes.front()).membership().roster.digest())
			are_rosters_same = false;
	}
	unknown_placement_spans_.sample(are_places_known, cluster.env.queue.now);
	unequal_roster_spans_.sample(are_rosters_same, cluster.env.queue.now);
}

void RosterConvergence::print() const
{
	std::println("roster-convergence: a node not taken to be where it is by every other, {}",
		unknown_placement_spans_.describe());
	std::println("roster-convergence: the rosters not all the same, {}", unequal_roster_spans_.describe());
}

}  // namespace simulator
