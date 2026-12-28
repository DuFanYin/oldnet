// The oracle watches a simulated run (ClusterWatcher), checks it as it goes and judges it at its end. It only reads the
// cluster. It judges four things:
// - correct, whatever the faults: every token and every step's KV cache is that of the reference, the request computed
//   in one place (RunRecord::failures). A node has what its record says it has, begins no step of a request that its
//   storage says ended, and has at most one KV cache.
// - complete: while the connected nodes (GroundTruth::connected_nodes) can compute a request, every request that should
//   make progress does so within the longest time a recovery may take, until its requester has every token. That time
//   depends on what was lost (RecoveryBound). Nothing else about the faults counts.
// - sparing: a KV cache goes back only if its own node fails or moves. Only a failure leaves a shard without a node.
//   Nothing is kept of a request that is over. A node that can compute its next step does so.
// - in time: no part of a recovery takes much longer than the resources allow (RecoveryPace).
// It also counts, without judging them, the steps that nodes replay from their logs and the KV caches that go back.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/request_steps.h"
#include "simulator/cluster/simulated_cluster.h"
#include "simulator/oracle/ground_truth.h"
#include "simulator/oracle/recovery_pace.h"

namespace simulator {

// The longest a recovery may take, from the run's facts (recovery_bound_of, simulator/run/build.h) and from what was
// lost. First the loss is found and nodes move to where they are needed. Then the nodes that lack their shard's weights
// pull them, all from one node, which shares its uplink among them. Then a shard is loaded. Then the shards behind make
// their missing steps again, up to the next one, each stage at another step, as in a pipeline.
struct RecoveryBound {
	double detect_s = 0;
	double pull_s = 0;   // to pull and write one shard's weights, for each node that pulls at once
	int max_pulls = 0;   // more pulls than this take no longer
	double load_s = 0;   // to load a shard
	double chunk_s = 0;  // a step of a prompt chunk, on the slowest stage
	double token_s = 0;  // a step of one token, on the slowest stage
	int stages = 1;
	// The time until step `next` is made, if the shard furthest behind lacks the `behind` steps before it and
	// `pulls` nodes pull their shard's weights.
	double longest_s(const protocol::RequestSteps &steps, int32_t next, int32_t behind, int pulls) const;
};

struct Oracle final : ClusterWatcher {
	Oracle(const SimulatedCluster &cluster, const RecoveryBound &recovery, const RecoveryRates &rates)
		: cluster(cluster),
		  truth(cluster),
		  graph(cluster.env.graph),
		  recovery_bound(recovery),
		  pace(truth, rates)
	{
	}
	const SimulatedCluster &cluster;
	const GroundTruth truth;
	const protocol::Graph &graph;  // of the layout: every node on its home shard
	const RecoveryBound recovery_bound;

	// ---- as the run goes
	void on_input_handled(int node, const protocol::NodeState &before) override;
	void on_second() override;
	// Nothing more is expected for the request. Its requester has every token, went away, or asked its next
	// request; or it is cut off for good, and the last step is made or no node has the request.
	bool is_over(uint32_t request) const;

	// ---- after it
	struct Verdict {
		std::vector<std::string> problems;
		// Failed checks of steps and wrong tokens at the requesters. Counted whether the run finished or not.
		size_t wrong_count = 0;
	};
	Verdict verify() const;
	// What nodes still keep of requests that ended (NothingKeptAfterDone: nothing).
	std::vector<std::string> find_unreleased_state() const;
	// Where each request waits, for a run that did not finish.
	std::vector<std::string> describe_waiting(size_t max_nodes = 16) const;

	// ---- what it found: not correct
	std::vector<std::string> broken_rules;   // rules a node's process must keep, broken
	std::vector<std::string> false_records;  // what a node said it had, and had not

	// ---- what it found: not complete
	std::vector<std::string> stalled_requests;  // no progress for longer than a recovery may take
	double max_stall_share = 0;                 // the largest share of that time that was used (1: all)

	// ---- what it found: not sparing
	// KV caches that went back although their node neither failed nor moved. Nothing in the protocol may ask a node
	// to give up its KV cache for another node.
	std::vector<std::string> unexcused_rollbacks;
	// A node moved off its shard, no running node is on the shard, and no failure excuses that. A failure excuses
	// it only if it hit the node on whose word this one left (Node::move_confirmed_by), or the node on whose word
	// that one had left the shard, and so on, after that word was given.
	struct EmptiedShard {
		uint64_t at = 0;  // when it left
		int node = protocol::no_node;
		int shard = protocol::no_shard;        // the shard it left
		int confirmed_by = protocol::no_node;  // the node on whose word it left (no_node: none)
	};
	std::vector<EmptiedShard> emptied_shards;
	uint64_t idle_count = 0;  // in which a node had its next step's inputs and did not begin it
	std::string first_idle;   // describes the first of them

	// ---- what it found: not in time
	RecoveryPace pace;

	// ---- counted, not judged
	// Steps begun although the node's log of the stage already held everything they take from other nodes.
	uint64_t replayed_step_count = 0;
	// How often a KV cache went back to an earlier step, or to none, while the lane stayed on its request. A
	// process that started again has a new KV cache, which does not count.
	uint64_t kv_cache_rollback_count = 0;
	// By request: when its last token was made, whether or not its requester was there to take it.
	std::map<uint32_t, uint64_t> last_token_made_at;

private:
	// ---- the start of a message
	std::string at_node(int node) const;             // the time and the node
	std::string at_node_on_request(int node) const;  // the same, with its shard and its lane's request

	const protocol::Node &process_of(int node) const { return *cluster.nodes[(size_t)node].device.node; }
	uint32_t request_of(int node) const { return cluster.env.number_in_run(process_of(node).lane().request()); }

	// ---- after an input: its KV cache, and the step it begins
	void check_one_kv_cache(int node);
	void check_rollback(int node, const protocol::NodeState &before);
	void check_step_start(int node);
	bool is_replayed_step(int node) const;
	void record_last_token_time(int node);

	// ---- after an input: what its record claims
	// The two parts of a log: the values every shard of the stage logs alike, and the shard's own partial sums of
	// the handoff.
	enum class LogPart { shared, handoff_partial_sums };
	void check_record(int node, const protocol::LogProgress &already_checked);
	void check_claim(int node, const protocol::ValueName &name);
	bool is_in_any_log(int node, const protocol::ValueName &name) const;
	void check_log(int node, LogPart part, int32_t from);
	void check_values_of_other_stages(int node);
	void check_values_of_step(int node);

	// ---- after an input: the shard it left
	// How a node last left a shard.
	struct Departure {
		int32_t confirmed_by = protocol::no_node;        // the node on whose word it left (no_node: none)
		protocol::Incarnation confirmed_by_incarnation;  // the incarnation that gave the word
		uint32_t incarnation_number = 0;                 // the process that left (SimulatedDevice::incarnation)
	};
	void check_shard_left(int node, int shard);
	bool is_any_node_on(int shard, int except) const;
	bool is_excused_by_failure(const Departure &departure, int shard) const;

	std::map<std::pair<int, int>, Departure> departures_;  // by node and shard
	std::map<int, uint32_t> incarnations_;                 // by node: its process when it was last looked at
	std::map<int, uint64_t> lost_log_versions_;            // by node: its storage's lost_log_version then

	// ---- every second: idle nodes, and requests that stand still
	void check_not_idle(int node);
	// What a request stands on at one node, as of a second.
	struct NodePosition {
		uint64_t life = 0;                 // SimulatedDevice::life (0: the node is not connected)
		int shard = protocol::no_shard;    // the shard it is on
		int32_t step = protocol::no_step;  // the last step in its KV cache of the request

		bool is_connected() const { return life != 0; }
	};
	// How far a request is. Both numbers only grow, until the request loses something it stands on.
	struct Progress {
		bool has_started = false;
		int32_t last_step_made = protocol::no_step;
		size_t token_count = 0;
		// The seconds without progress in which there should have been some, since the last progress or loss;
		// and the most that RecoveryBound::longest_s has to count with in them.
		double stalled_s = 0;
		int32_t max_steps_behind = 0;
		int max_pulls = 0;
		bool is_reported = false;  // the stall was reported
	};
	struct WatchedRequest {
		std::vector<NodePosition> positions;  // by node
		Progress progress;
	};
	std::map<uint32_t, WatchedRequest> watched_requests_;  // by request

	std::vector<NodePosition> positions_for(uint32_t request, const std::vector<int> &connected_nodes) const;
	bool is_position_lost(const std::vector<NodePosition> &before, const std::vector<NodePosition> &now) const;
	int pulls_to_come(const std::vector<int> &connected_nodes) const;
	void update_progress(uint32_t request, const std::vector<int> &connected_nodes, WatchedRequest &watched) const;
	bool should_progress(uint32_t request, const std::vector<int> &connected_nodes, uint32_t to_compute,
		const Progress &progress) const;
	int32_t slowest_shard_step(const std::vector<NodePosition> &positions) const;
	void add_stalled_second(WatchedRequest &watched, int pulls) const;
	void check_not_stalled(uint32_t request, WatchedRequest &watched);
	std::string describe_stall(
		uint32_t request, const std::vector<NodePosition> &positions, int32_t last_step) const;

	// ---- at the end
	std::vector<std::string> describe_emptied_shards() const;
	size_t check_requester_tokens(uint32_t request, std::vector<std::string> &problems) const;
	void check_node_tokens(uint32_t request, std::vector<std::string> &problems) const;
	std::vector<std::string> find_unreleased_state_on(int node, uint32_t request) const;
};

}  // namespace simulator
