// Times each part of a recovery on the facts of the run (recovery_facts.h) and compares it with the time it is due to
// take. The due time follows from how fast the links and storages are (recovery_rates.h), after what goes ahead of the
// part on them and what others ask of them at the same time. A part that takes more than max_ratio_of times its due
// time is slow, and the run does not pass (find_slow_parts).
//
// The copies that nodes pull, the steps of a request and the use of the cores are timed each by itself (copy_pace.h,
// step_pace.h, core_pace.h). Here it is followed which nodes run, on which shards, and which shards have none:
// - replaced: from when a shard loses its last node until a node moves to it. Due: a failure timeout; the time in which
//   a node's news reaches all, twice, because two nodes may move to the same shard; and the ask for the word that a
//   node needs before it leaves its shard. The timeout counts from the last failure, or from when a node last ran
//   again: that node may be the one to move, and it has to listen as long.
// - loaded: from when a node's storage has the weights of its shard until its compute side has them. Due: what is left
//   of the read of the shard that it came from, because a load begins when the one before it is over; the read; and
//   what the storage reads meanwhile for the nodes that pull from it.
//
// Nothing is timed while the running nodes do not all reach each other or cannot compute a request. A part is dropped
// if its node is stopped or fails. A node that restarts on the shard it had left is no replacement.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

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
	// Everything that a node sends except weights and tables.
	void on_sent_ahead_of_weights(int from, size_t bytes) { copies_.on_sent_ahead_of_weights(from, bytes); }
	void on_value_sent_to(int to, size_t bytes) { copies_.on_value_sent_to(to, bytes); }
	void on_run_end();

	const std::vector<MeasuredPart> &measured_parts() const { return measured_.all(); }
	std::vector<std::string> find_slow_parts() const;  // a line for each slow part, those under way included

private:
	// ---- a node
	enum class NodeActivity { none, pulling, loading };
	struct WatchedNode {  // as last looked at
		uint64_t power_epoch = 0;
		uint64_t since = 0;  // it came to its shard; after a pull: it began to load
		int shard = protocol::no_shard;
		NodeActivity activity = NodeActivity::none;
		bool is_down = false;  // it failed or was stopped, and has not run since
		// It came while its storage still read the shard that it left: how long that read takes from `since`
		// on.
		double read_ahead_s = 0;
	};
	void update_node(int node);
	void record_arrival(int node, WatchedNode &state);
	void record_pulled(int node, WatchedNode &state);
	void record_loaded(int node, WatchedNode &state);
	double rest_of_load_s(int node) const;

	// ---- a shard with no node
	struct VacantShard {
		uint64_t since = 0;
		uint64_t due_at = 0;  // a node should have come by then
	};
	void record_vacant_shard(int shard, uint64_t since);
	uint64_t replacement_due_at(uint64_t failed) const;
	void postpone_replacements(uint64_t failed);
	std::vector<std::string> find_late_replacements() const;

	// ---- every second
	std::set<int> running_nodes() const;
	void stop_measuring(const std::set<int> &running);
	std::map<int, uint64_t> record_failures(const std::set<int> &running);

	const SimulatedCluster &cluster_;
	RecoveryFacts facts_;
	MeasuredParts measured_;
	CopyPace copies_;
	StepPace steps_;
	CorePace cores_;

	std::set<int> running_;  // as of the last second, and those that came since
	std::map<int, WatchedNode> watched_nodes_;
	std::map<int, VacantShard> vacant_shards_;  // by shard
};

}  // namespace simulator
