// The weights and tables that storages take in while a request goes on, and which storages they keep busy.
#pragma once
#include <set>

#include "simulator/oracle/ground_truth.h"
#include "simulator/oracle/recovery_rates.h"

namespace simulator {

class CopiesUnderWay {
public:
	explicit CopiesUnderWay(const GroundTruth &truth);

	// The node's storage takes in a copy, or has what another one takes in.
	bool use_storage_of(int node) const;
	// For some stage, every storage with its tables is in use for a copy.
	bool delay_table_rows() const;
	// The least that a step takes beside them (0: there are none). A storage takes one turn after another, and what
	// a step waits for goes before the next turn of a copy. So the write of a log waits for one turn, and
	// steps_per_turn steps go by for each.
	double min_step_s(const RecoveryRates &rates, double log_s, int steps_per_turn) const;

private:
	const SimulatedCluster &cluster_;
	StorageContents missing_;
	std::set<int> takers_;
};

}  // namespace simulator
