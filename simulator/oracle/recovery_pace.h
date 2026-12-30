// Times each part of a recovery on the facts of the run (recovery_facts.h) and compares it with the time it is due to
// take. The due time follows from how fast the links and storages are (recovery_rates.h), after what goes ahead of the
// part on them and what others ask of them at the same time. Where that time is a bound, a part that takes longer
// fails the run (find_parts_over_bound). Where it is an average, the part is only measured: how a batch of runs
// compares with it is for whoever reads their records (experiments/record/parts.py).
//
// The copies that nodes pull, the steps of a request and the use of the cores are timed each by itself (copy_pace.h,
// step_pace.h, core_pace.h). Here it is followed which nodes run, on which shards, and which shards have none:
// - replaced: from when a shard loses its last node until a node moves to it. Due, and at the most: a failure timeout,
//   by which every node misses the lost ones; the time in which a node's news reaches all, twice, for the moves that
//   nodes made before that and then for those that they made before they knew of the first ones; and the ask for the
//   word that a node needs before it leaves its shard. No move leaves a shard vacant (decide_move). The timeout counts
//   from the last failure, or from when a node last ran again: that node may be the one to move, and it has to listen
//   as long.
//
// Nothing is timed while the running nodes do not all reach each other or cannot compute a request. A part that
// something cuts short, such as a loss of its node, counts only if it was over its bound by then (MeasuredParts), as
// one under way when the run ends does. A node that restarts on the shard it had left is no replacement.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "common/time.h"
#include "protocol/base/names.h"
#include "simulator/oracle/copy_pace.h"
#include "simulator/oracle/core_pace.h"
#include "simulator/oracle/recovery_facts.h"
#include "simulator/oracle/recovery_part.h"
#include "simulator/oracle/step_pace.h"

namespace simulator {

class RecoveryPace {
public:
	RecoveryPace(const GroundTruth &truth, const RecoveryRates &rates)
		: cluster_(truth.cluster),
		  facts_{ .truth = truth, .rates = rates },
		  copies_(facts_, measured_),
		  steps_(facts_, measured_),
		  cores_(facts_, measured_)
	{
	}
	// What times a part refers to the facts and the measured parts here.
	RecoveryPace(const RecoveryPace &) = delete;
	RecoveryPace &operator=(const RecoveryPace &) = delete;

	void on_input_handled(int node, bool has_kv_cache_step_changed);
	// feasible: the connected nodes can compute a request. requests_to_progress: those that should make progress.
	void on_second(
		const std::vector<int> &connected_nodes, bool feasible, const std::set<uint32_t> &requests_to_progress);
	void on_run_end();

	const std::vector<MeasuredPart> &measured_parts() const { return measured_.all(); }
	const auto &unjudged_parts() const { return measured_.unjudged(); }  // by part and reason: how many
	// A line for each part that took longer than its bound, a shard that is still without a node included.
	std::vector<std::string> find_parts_over_bound() const;
	// The copies and the catching up that are under way, each as measured so far.
	std::vector<MeasuredPart> parts_under_way() const;

private:
	// ---- a node
	enum class NodeActivity { none, pulling, loading };
	struct WatchedNode {  // as last looked at
		uint64_t power_epoch = 0;
		int shard = protocol::no_shard;
		NodeActivity activity = NodeActivity::none;
		bool is_down = false;  // it failed or was stopped, and has not run since
	};
	void update_node(int node);
	void record_arrival(int node, WatchedNode &state);
	void record_pulled(int node, WatchedNode &state);
	void record_loaded(int node, WatchedNode &state);

	// ---- a shard with no node
	struct VacantShard {
		Time since;
		Time due_at;  // a node should have come by then
	};
	void record_vacant_shard(int shard, Time since);
	Time replacement_due_at(Time failed) const;
	void postpone_replacements(Time failed);
	MeasuredPart measured_until(Time until, int shard, const VacantShard &vacant_shard) const;
	std::vector<std::string> find_late_replacements() const;

	// ---- every second
	std::set<int> running_nodes() const;
	Time nodes_changed_at() const;  // the last failure that no look has seen yet, and else now
	void stop_measuring(const std::set<int> &running);
	std::map<int, Time> record_failures(const std::set<int> &running);

	const SimulatedCluster &cluster_;
	RecoveryFacts facts_;
	MeasuredParts measured_;
	CopyPace copies_;
	StepPace steps_;
	CorePace cores_;

	Time looked_at_;         // the last second
	std::set<int> running_;  // as of then, and those that came since
	std::map<int, WatchedNode> watched_nodes_;
	std::map<int, VacantShard> vacant_shards_;  // by shard
};

}  // namespace simulator
