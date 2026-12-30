// What the parts of a recovery are timed by: the run, how fast things go in it, and what held at the last second.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "simulator/oracle/ground_truth.h"
#include "simulator/oracle/recovery_rates.h"

namespace simulator {

struct RecoveryFacts {
	const GroundTruth &truth;
	const RecoveryRates rates;

	// ---- as of the last second
	std::vector<int> connected_nodes = {};         // empty: nothing is timed
	std::set<uint32_t> requests_to_progress = {};  // that should make progress

	// By node, the shard that it is on, or was when it was lost. Without an entry it is on its home shard.
	std::map<int, int> last_shards = {};
	int last_shard_of(int node) const
	{
		const auto it = last_shards.find(node);
		return it != last_shards.end() ? it->second : truth.cluster.env.layout.home_shard(node);
	}

	bool is_measuring() const { return !connected_nodes.empty(); }
	double now_s() const { return common::ns_to_s(truth.cluster.env.queue.now.ns()); }
	const RecoveryRates::Storage &storage_rates_of(int node) const
	{
		return rates.storage_by_device_kind[truth.cluster.env.devices.kind_or_nominal(node)];
	}
	// How many times longer its core takes over the same work than the nominal device's.
	double core_slowdown_of(int node) const
	{
		const device::Devices &devices = truth.cluster.env.devices;
		const uint64_t nominal_ps = devices.nominal().core.instruction_ps;
		return nominal_ps ? common::ratio(devices.at(node).core.instruction_ps, nominal_ps) : 1;
	}
};

// Of the step: a prompt's chunk, or a token.
const RecoveryRates::Step &step_rates(const RecoveryFacts &facts, uint32_t request, int32_t step);
// By shard, the nodes that compute it now, in the order in which nodes are paired (RecoveryRates::Step).
NodesByShard<int> nodes_in_pairing_order(const RecoveryFacts &facts);
// By stage: RecoveryRates::Step::pacing_device_kinds, of the nodes that compute now.
common::IndexedVector<int> pacing_device_kinds(const RecoveryFacts &facts);

}  // namespace simulator
