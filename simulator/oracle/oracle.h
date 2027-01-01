// The oracle watches a simulated run (ClusterWatcher), checks it as it goes and judges it at its end. It judges four
// things:
// - correct, whatever the faults: every token and every step's KV cache is the reference's (RunRecord::failed_checks).
//   A node has what its record says it has, begins no step of a request that its storage says ended, and has at most
//   one KV cache.
// - complete: while the connected nodes (GroundTruth::connected_nodes) can compute a request, every request that should
//   make progress does so within the longest time a recovery may take, until its requester has every token. That time
//   depends only on what was lost (RecoveryBound).
// - sparing: a KV cache goes back only if its own node fails or moves. Only a failure leaves a shard without a node.
//   Nothing is kept of a request that is over. A node that can compute its next step does so.
// - in time: no part of a recovery that has a bound takes longer (RecoveryPace), and no node stops asking for a value
//   that the node it asked last could give it at once (check_no_idle_wait). What a part takes on average is measured
//   and not judged: one run says nothing of an average.
//
// Each thing it finds wrong the run says as an event, `problem`. Whoever judges a run by its record
// (experiments/record/verdict.py) finds for itself what the events tell: the tokens, the requests that ended, the
// failed checks, the KV caches that went back, what was kept, how long a recovery took. These the record does not
// tell, and only the oracle judges:
// - a node's rules (violated_rules): how many KV caches its compute side holds, and what its storage says ended;
// - a node's record (false_records): each name it claims, against what its log and its memory hold;
// - the tokens in a node's log (check_node_tokens);
// - an idle node (check_not_idle): whether its next step's inputs are in its memory;
// - an idle wait (check_no_idle_wait): whether the node that a value was last asked of holds it;
// - a shard left with no node (emptied_shards): whether the node whose word the mover went by is still that process;
// - the parts of a recovery (RecoveryPace): what each was due to take needs who used whose uplink, pair by pair;
// - the simulation's own accounts: the memory budget's premises, an optimization that is off, a device's memory, and
//   the protocol's share of a core (simulator/run/run.cpp).
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "common/indexed_vector.h"
#include "common/time.h"
#include "planning/recovery_bound.h"
#include "protocol/base/graph.h"
#include "protocol/base/request_steps.h"
#include "simulator/cluster/simulated_cluster.h"
#include "simulator/oracle/ground_truth.h"
#include "simulator/oracle/recovery_pace.h"

namespace simulator {

// One thing that a run's judges found wrong: the sentence, and in a word what kind of thing it is, for whoever counts
// the problems of many runs.
//   wrong          a check failed                    rule           a node broke a rule of the protocol
//   record         a node's record was false         stall          a request stood still too long
//   rollback       a KV cache went back for others   slow           a part of a recovery took longer than its bound
//   idle           a node idle with its inputs       emptied        a shard was left with no node
//   wait           a node stopped asking for what it could be given
//   no-requester   a request's requester not started unfinished     a request did not come to its end
//   token          a requester's token is wrong      log-token      a token in a node's log is wrong
//   memory         a device's memory was exceeded    budget         a premise of the memory budget broke
//   disabled       an optimization that is off acted cost           the protocol took too much of a core
//   unreleased     kept after its request ended
struct Problem {
	const char *kind;
	std::string text;
};

// The longest a recovery may take, of this run's facts (recovery_bound_of, simulator/run/run_rates.h).
using planning::RecoveryBound;

struct Oracle final : ClusterWatcher {
	Oracle(const SimulatedCluster &run, const RecoveryBound &recovery, const RecoveryRates &rates)
		: cluster(run),
		  truth(cluster),
		  graph(cluster.env.graph),
		  recovery_bound(recovery),
		  pace(truth, rates)
	{
	}
	const SimulatedCluster &cluster;
	const GroundTruth truth;
	const protocol::Graph &graph;
	const RecoveryBound recovery_bound;

	// ---- as the run goes
	void on_input_handled(int node, const protocol::NodeState &before) override;
	void on_second() override;
	// Nothing more is expected for the request. Its requester has every token, went away, or asked its next
	// request; or it is cut off for good, and the last step is made or no node has the request.
	bool is_over(uint32_t request) const;

	// ---- after it
	struct Verdict {
		std::vector<Problem> problems;
		size_t wrong_count = 0;  // failed checks, and wrong tokens at the requesters
	};
	Verdict verify() const;
	// What nodes still keep of requests that ended.
	std::vector<std::string> find_unreleased_state() const;
	// Where each request waits, for a run that did not finish.
	std::vector<std::string> describe_waiting(size_t max_nodes = 16) const;

	// ---- what it found: not correct
	std::vector<std::string> violated_rules;
	std::vector<std::string> false_records;  // what a node said it had, and had not

	// ---- what it found: not complete
	std::vector<std::string> stalled_requests;  // no progress for longer than a recovery may take
	double max_stall_share = 0;                 // the largest share of that time that was used

	// ---- what it found: not sparing
	// KV caches that went back although their node neither failed nor moved.
	std::vector<std::string> unexcused_rollbacks;
	// A node moved off its shard, no running node is on the shard, and no failure excuses that
	// (is_excused_by_failure).
	struct EmptiedShard {
		Time at;
		int node = protocol::no_node;
		int shard = protocol::no_shard;
		int confirmed_by = protocol::no_node;  // Node::move_confirmed_by
	};
	std::vector<EmptiedShard> emptied_shards;
	uint64_t idle_count = 0;  // seconds, over all nodes, with the next step's inputs there and no step begun
	std::string first_idle;   // describes the first of them

	// ---- what it found: not in time
	RecoveryPace pace;
	std::vector<std::string> idle_waits;  // a value whose node stopped asking the one that could give it at once

	// ---- counted, not judged
	// Steps begun when the node's log of the stage already held everything they take from other nodes.
	uint64_t replayed_step_count = 0;
	uint64_t installed_snapshot_count = 0;  // times a node's KV cache was made from a snapshot
	// How often a KV cache went back to an earlier step, or to none, within one process and one request.
	uint64_t kv_cache_rollback_count = 0;
	// By request: whether or not its requester was there to take it.
	std::map<uint32_t, Time> last_token_produced_at;

private:
	// ---- the start of a message: the time and the node; also its shard and its lane's request
	std::string at_node(int node) const;
	std::string at_node_on_request(int node) const;

	const protocol::Node &process_of(int node) const { return *cluster.nodes[node].device.node; }
	uint32_t request_of(int node) const { return cluster.env.number_in_run(process_of(node).lane().request()); }

	// ---- after an input: its KV cache, and the step it begins
	void check_one_kv_cache(int node);
	// A node's KV cache includes no step that its stage's log is not whole through, in both counts
	// (protocol::LogProgress): it is asked for the values of every step up to there, and can compute none again.
	void check_kv_cache_within_log(int node);
	void check_rollback(int node, const protocol::NodeState &before);
	void check_step_start(int node);
	bool is_replayed_step(int node) const;
	void record_last_token_time(int node);

	// ---- after an input: what its record claims
	// The parts of a log that a record covers apart (LogProgress).
	enum class LogPart { shared, handoff_partial_sums };
	void check_record(int node, const protocol::LogProgress &already_checked);
	void check_claim(int node, const protocol::ValueName &name);
	bool is_in_any_log(int node, const protocol::ValueName &name) const;
	void check_log(int node, LogPart part, int32_t from);
	void check_values_of_other_stages(int node);
	void check_values_of_step(int node);

	// ---- after an input: the shard it left
	struct Move {
		int32_t confirmed_by = protocol::no_node;        // Node::move_confirmed_by
		protocol::Incarnation confirmed_by_incarnation;  // of that node
		uint32_t incarnation_number = 0;                 // of the node that left
	};
	void check_shard_left(int node, int shard);
	bool is_any_node_on(int shard, int except) const;
	bool is_excused_by_failure(const Move &move, int shard) const;

	std::map<std::pair<int, int>, Move> moves_;  // by node and the shard it left: the last time
	std::map<int, uint32_t> incarnations_;       // by node, as of its last input
	std::map<int, uint64_t> lost_log_versions_;  // the same (FakeStorage::lost_log_version)

	// ---- every second: idle nodes, and requests that stand still
	void check_not_idle(int node);
	// A value that a node lacks and could be given at once, of a node that it has stopped asking.
	void check_no_idle_wait(int node);
	bool can_be_given_now(
		int node, int asked_node, const protocol::ValueName &name, protocol::Priority priority) const;
	std::set<std::pair<int, protocol::ValueName>> reported_waits_;  // by the node that waits, and the value
	// The values that a node could have asked for and been given at once, each since when on the node's clock, as
	// seen at every second since then. power_epoch: the node's when they were seen.
	struct IdleWaits {
		uint64_t power_epoch = 0;
		std::map<protocol::ValueName, Time> since;
	};
	std::map<int, IdleWaits> idle_since_;  // by node
	// What a request stands on at one node, as of a second.
	struct NodePosition {
		uint64_t power_epoch = 0;  // 0: the node is not connected
		int shard = protocol::no_shard;
		int32_t step = protocol::no_step;  // the last in its KV cache of the request

		bool is_connected() const { return power_epoch != 0; }
	};
	// How far a request is, since it last lost something it stood on.
	struct Progress {
		bool has_started = false;
		int32_t last_produced_step = protocol::no_step;
		int token_count = 0;
		// The seconds in which there should have been progress, since the last progress or loss; and the most
		// that RecoveryBound::longest_s has to count with in them.
		double stalled_s = 0;
		int32_t max_steps_behind = 0;
		int max_pulls = 0;
		bool is_reported = false;
	};
	struct WatchedRequest {
		common::IndexedVector<NodePosition> positions;  // by node
		Progress progress;
	};
	std::map<uint32_t, WatchedRequest> watched_requests_;  // by request

	common::IndexedVector<NodePosition> positions_for(
		uint32_t request, const std::vector<int> &connected_nodes) const;
	bool is_position_lost(const common::IndexedVector<NodePosition> &before,
		const common::IndexedVector<NodePosition> &now) const;
	int pulls_to_come(const std::vector<int> &connected_nodes) const;
	void update_progress(uint32_t request, const std::vector<int> &connected_nodes, WatchedRequest &watched) const;
	bool should_progress(uint32_t request, const std::vector<int> &connected_nodes, uint32_t to_compute,
		const Progress &progress) const;
	int32_t slowest_shard_step(const common::IndexedVector<NodePosition> &positions) const;
	void add_stalled_second(WatchedRequest &watched, int pulls) const;
	void check_not_stalled(uint32_t request, WatchedRequest &watched);
	std::string describe_stall(
		uint32_t request, const common::IndexedVector<NodePosition> &positions, int32_t last_step) const;

	// ---- at the end
	std::vector<std::string> describe_emptied_shards() const;
	size_t check_requester_tokens(uint32_t request, std::vector<Problem> &problems) const;
	void check_node_tokens(uint32_t request, std::vector<Problem> &problems) const;
	std::vector<std::string> find_unreleased_state_on(int node, uint32_t request) const;
};

}  // namespace simulator
