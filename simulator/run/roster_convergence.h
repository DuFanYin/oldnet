// --roster-convergence: the spans of time in which some node that runs and is not cut off had another on a shard that
// it is not on (Placement), and those in which not all their rosters were equal.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "common/time.h"
#include "simulator/cluster/simulated_cluster.h"

namespace simulator {

class RosterConvergence {
public:
	// Looks at every node at each call: the caller sets how often.
	void sample(const SimulatedCluster &cluster);
	void print() const;

private:
	class UnsettledSpans {
	public:
		void sample(bool is_unsettled, common::Time now);
		std::string describe() const;

	private:
		std::vector<std::pair<common::Time, common::Duration>> spans_;  // start and length
		bool is_open_ = false;                                          // the last span is not over
	};
	UnsettledSpans unknown_placement_spans_;
	UnsettledSpans unequal_roster_spans_;
};

}  // namespace simulator
