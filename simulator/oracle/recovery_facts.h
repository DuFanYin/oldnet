// What the parts of a recovery are timed by: the run, how fast things go in it, and what held at the last second.
#pragma once
#include <cstddef>
#include <cstdint>
#include <set>
#include <vector>

#include "simulator/oracle/ground_truth.h"
#include "simulator/oracle/recovery_rates.h"

namespace simulator {

struct RecoveryFacts {
	const GroundTruth &truth;
	const RecoveryRates rates;

	// ---- as of the last second
	std::vector<int> connected_nodes = {};         // empty: nothing is timed
	std::set<uint32_t> requests_to_progress = {};  // that should make progress

	bool is_measuring() const { return !connected_nodes.empty(); }
	double now_s() const { return truth.cluster.env.queue.now / 1e9; }
	const RecoveryRates::Storage &storage_rates_of(int node) const
	{
		return rates.storage_by_device_kind.at((size_t)truth.cluster.env.devices.kind_or_nominal(node));
	}
};

}  // namespace simulator
