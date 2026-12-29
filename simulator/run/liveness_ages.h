// --liveness-ages: how long ago each running node last knew each other node alive (Liveness::last_known_alive, by its
// own clock). An age counts at most from when the node started, or began to hear others again
// (Liveness::connected_since). For each second it gives the maximum over its samples of each of these:
// - among nodes that run and are not cut off: the oldest age, the median, the age that one pair in a thousand reaches,
//   and how many pairs wrongly take the other as failed;
// - for nodes that do not run or are cut off: how many pairs do not take them as failed yet.
#pragma once
#include <cstdint>
#include <map>

#include "common/time.h"
#include "simulator/cluster/simulated_cluster.h"

namespace simulator {

class LivenessAges {
public:
	// Does nothing until the next sample is due.
	void sample(const SimulatedCluster &cluster);
	void print() const;

private:
	struct Ages {
		common::Duration oldest;
		common::Duration median;
		common::Duration reached_by_one_in_thousand;
		size_t misjudgements = 0;       // pairs in which a running node is taken as failed
		size_t unnoticed_failures = 0;  // pairs in which one that does not run is not

		void keep_max(const Ages &other);  // field by field
	};
	static Ages ages_now(const SimulatedCluster &cluster);

	std::map<uint64_t, Ages> samples_;  // by second
	common::Time next_sample_at_;
};

}  // namespace simulator
