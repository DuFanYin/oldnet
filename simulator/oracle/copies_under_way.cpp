#include "simulator/oracle/copies_under_way.h"

#include <algorithm>

namespace simulator {

CopiesUnderWay::CopiesUnderWay(const GroundTruth &truth)
	: cluster_(truth.cluster)
{
	for (const SimulatedNode &simulated_node : cluster_.nodes) {
		const int node = simulated_node.device.id;
		if (!cluster_.is_running(node))
			continue;
		StorageContents missing = truth.missing_objects(node);
		if (missing.empty())
			continue;
		takers_.insert(node);
		missing_.shards.merge(missing.shards);
		missing_.tables.merge(missing.tables);
	}
}

bool CopiesUnderWay::use_storage_of(int node) const
{
	const FakeStorage &storage = cluster_.nodes[node].storage;
	return takers_.contains(node) ||
		std::ranges::any_of(missing_.shards, [&](int shard) { return storage.shards.contains(shard); }) ||
		std::ranges::any_of(missing_.tables, [&](int stage) { return storage.tables.contains(stage); });
}

bool CopiesUnderWay::delay_table_rows() const
{
	const auto can_read_at_once = [&](const SimulatedNode &simulated_node, int stage) {
		const int node = simulated_node.device.id;
		return cluster_.is_running(node) && simulated_node.storage.tables.contains(stage) &&
			!use_storage_of(node);
	};
	return std::ranges::any_of(cluster_.env.layout.table_stages, [&](int stage) {
		return std::ranges::none_of(cluster_.nodes,
			[&](const SimulatedNode &simulated_node) { return can_read_at_once(simulated_node, stage); });
	});
}

double CopiesUnderWay::min_step_s(const RecoveryRates &rates, double log_s, int steps_per_turn) const
{
	return takers_.empty() ? 0 : rates.max_storage_turn_s / steps_per_turn + log_s;
}

}  // namespace simulator
