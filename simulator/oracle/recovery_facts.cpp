#include "simulator/oracle/recovery_facts.h"

#include <algorithm>

using common::IndexedVector;
using namespace protocol;

namespace simulator {

const RecoveryRates::Step &step_rates(const RecoveryFacts &facts, uint32_t request, int32_t step)
{
	const RequestSteps &steps = facts.truth.cluster.env.references.at(request).steps;
	const bool is_chunk = steps.token_count(std::clamp(step, 0, steps.step_count() - 1)) > 1;
	return is_chunk ? facts.rates.chunk_step : facts.rates.token_step;
}

NodesByShard<int> nodes_in_pairing_order(const RecoveryFacts &facts)
{
	const Layout &layout = facts.truth.cluster.env.layout;
	std::vector<GroundTruth::LoadedNode> nodes = facts.truth.nodes_with_loaded_shard();
	// A shard's list has the nodes that began on it before those that came to it.
	std::ranges::stable_partition(nodes,
		[&](const GroundTruth::LoadedNode &loaded) { return layout.home_shard(loaded.node) == loaded.shard; });
	NodesByShard<int> by_shard(layout.S);
	for (const auto &[node, shard] : nodes)
		by_shard[shard].push_back(node);
	return by_shard;
}

IndexedVector<int> pacing_device_kinds(const RecoveryFacts &facts)
{
	NodesByShard<int> kinds = nodes_in_pairing_order(facts);
	for (IndexedVector<int> &of_shard : kinds)
		for (int &node : of_shard)
			node = facts.truth.cluster.env.devices.kind_or_nominal(node);
	return facts.rates.token_step.pacing_device_kinds(kinds);
}

}  // namespace simulator
