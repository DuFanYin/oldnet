// --roster-convergence: how long the nodes take to know where each other is. At every tick it looks at the nodes that
// run and are not cut off: whether each has every other on the shard it is really on (Placement, which decides whom it
// asks), and whether all their rosters are equal. At the end it prints the spans of time in which either was not so.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "simulator/cluster/simulated_cluster.h"

namespace simulator {

class RosterConvergence {
public:
	void sample(const SimulatedCluster &cluster);
	void print() const;

private:
	// The spans of time in which something was not settled.
	class UnsettledSpans {
	public:
		void sample(bool is_unsettled, uint64_t now);
		std::string describe() const;

	private:
		std::vector<std::pair<uint64_t, uint64_t>> spans_;  // start and length
		bool is_open_ = false;                              // the last span is not over
	};
	UnsettledSpans unknown_placement_spans_;
	UnsettledSpans unequal_roster_spans_;
};

}  // namespace simulator
