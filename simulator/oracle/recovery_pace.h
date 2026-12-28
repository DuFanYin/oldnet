// Times each part of a recovery on the facts of the run (ground_truth.h) and compares it with the time it is due to
// take. The due time follows from how fast the links and storages are (recovery_rates.h), after what goes ahead of the
// part on them and what others ask of them at the same time. A part that takes more than max_ratio_of times its due
// time is slow, and the run does not pass (find_slow_parts).
//
// - replaced: from when a shard loses its last node until a node moves to it. Due: a failure timeout, twice the time in
//   which one node's news reaches all, and an ask with its answer. The second spread of news is for two nodes that
//   moved to the same shard. The ask is for the word a node needs before it leaves its shard. The timeout counts from
//   the last failure, or from when a node last ran again: that node may be the one to move, and it has to listen as
//   long.
// - pulled: a node is on a shard whose weights neither its storage nor another node on the shard has, until it has
//   them. Due: their bytes over what the nodes that have them can send. That is each one's uplink, less what it sends
//   ahead of weights, and its storage's reads, shared among the nodes that pull from it. At the end of each range, lost
//   pieces are asked for again. The puller's downlink and storage are a limit too. Only this first copy of the shard
//   counts here. Once another node on the shard has the weights, nothing waits for the copy any more, and all of it
//   belongs to `refilled`.
// - loaded: from when its storage has the weights until its compute side has them. Due: the read, and what the storage
//   reads meanwhile for the nodes that pull from it: no more than these can take in from all that provide to them.
// - caught_up: from when every shard has a node that computes until each has one at the last step made. It also begins
//   when a request goes on although all nodes of a shard are behind by more than the current step. Due: for each step
//   the shard furthest behind lacks, the step's time or the time to write its log, whichever is longer; one more step
//   for each stage after the first; and more while storages take in copies (min_step_beside_copies_s).
// - resumed: from then until the last stage has made one more step. Due: a step through every stage and the head; after
//   a catch-up, the log writes that the step waits for (max_unwritten_steps steps); and with kept asks off, half a
//   round of asking on every stage (RecoveryRates::lone_value_delay_s). That half round is an allowance, not the exact
//   wait.
// - steady: the steps of one token after that, until something is lost or the request ends. Due: each a step through
//   every stage and the head, and more while storages take in copies.
// - refilled: a node pulls anything else, until its storage has it all: a further copy of its shard's weights, and the
//   shards and tables that the layout assigns to it. A node pulls one object at a time, its own shard first
//   (HostedShard::start_pull). So this begins when the node has no first copy to pull, and if it gets one to pull in
//   between, this begins again after it. Due: the bytes of one object after another, over what the nodes that have it
//   can send, from as many at once as the puller's downlink takes (Link::max_providers), once those have no first copy
//   to provide. The puller's downlink and storage are a limit too. The time in which nobody has the object does not
//   count. The time in which the node catches up on a request counts in what this took, but not in what is due.
// - core_steady, core_recovery: the share of a core that the work of the protocol and the kernel takes, on the node
//   where it is largest. The first is while a request goes on with nothing lost. The second is while something is lost,
//   or while the node's own storage lacks something.
//
// Nothing is timed while the running nodes do not all reach each other or cannot compute a request. A part is dropped
// if its node is stopped or fails. A pull or a refill that ends before it is done is measured only if all of it could
// have come by then. A node that restarts on the shard it had left is no replacement.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "protocol/base/names.h"
#include "simulator/oracle/ground_truth.h"
#include "simulator/oracle/recovery_rates.h"

namespace simulator {

enum class RecoveryPart { replaced, pulled, loaded, caught_up, resumed, steady, refilled, core_steady, core_recovery };
const char *name_of(RecoveryPart part);
// How many times its due time a part may take. Above that, the run does not pass.
double max_ratio_of(RecoveryPart part);

class RecoveryPace {
public:
	struct MeasuredPart {
		RecoveryPart part;
		// The node that came, pulled, loaded, caught up last, or made the step.
		int node = protocol::no_node;
		int shard = protocol::no_shard;
		uint32_t request = 0;   // (0: none)
		double ended_at_s = 0;  // when it ended, from the run's start
		double took_s = 0;      // for a core: how long it was busy
		double expected_s = 0;  // how long it was due to take; for a core: the time that was looked at

		double ratio_to_expected() const { return took_s / expected_s; }
	};

	RecoveryPace(const GroundTruth &truth, const RecoveryRates &rates)
		: truth_(truth),
		  cluster_(truth.cluster),
		  rates_(rates)
	{
	}

	// After an input of a node's process. has_kv_cache_step_changed: one of its KV caches is at another step than
	// before.
	void on_input_handled(int node, bool has_kv_cache_step_changed);
	// Once a second: the connected nodes, whether they can compute a request, and the requests that should make
	// progress.
	void on_second(
		const std::vector<int> &connected_nodes, bool feasible, const std::set<uint32_t> &requests_to_progress);
	// A node sent bytes that go ahead of weights or beside them: everything except weights and tables.
	void on_sent_ahead_of_weights(int from, size_t bytes);
	// The run is over: ends the steady steps under way and measures the cores.
	void on_run_end();

	std::vector<std::string> find_slow_parts() const;  // a line for each slow part, those under way included

	std::vector<MeasuredPart> measured_parts;

private:
	// ---- a node

	enum class NodeActivity { none, pulling, loading };
	struct WatchedNode {  // as last looked at
		uint64_t power_epoch = 0;
		uint64_t since = 0;  // when it came to its shard; after a pull, when it began to load
		int shard = protocol::no_shard;
		NodeActivity activity = NodeActivity::none;
		bool is_down = false;       // it failed or was stopped, and has not run since
		double storage_lent_s = 0;  // during a load: its storage's time for nodes that pull from it
	};
	void update_node(int node);
	void record_arrival(int node, WatchedNode &state);
	void record_pulled(int node, WatchedNode &state);
	void record_loaded(int node, WatchedNode &state);

	// ---- a shard with no node

	struct VacantShard {
		uint64_t since = 0;
		uint64_t due_at = 0;  // a node should have come by then
	};
	void record_vacant_shard(int shard, uint64_t since);
	uint64_t replacement_due_at(uint64_t failed) const;

	// ---- the weights: pulls, and storages being refilled

	// Bytes that come as fast as the links and storages allow, beside the other transfers.
	struct ExpectedTransfer {
		double total_bytes = 0;
		double bytes_not_expected = 0;  // those that could not have come yet
		double expected_s = 0;          // the time the others needed

		void advance(double arrived_bytes, double seconds);
		double total_expected_s(double answer_s) const;
	};
	struct Pull {
		int node = protocol::no_node;
		int shard = protocol::no_shard;
		ExpectedTransfer weights;
		double took_s = 0;  // the time in which a node could provide them
		// Its shard waits for this copy, as last looked at. The time only runs while that is so.
		bool is_first_copy = false;
		// False for a pull that was under way while timing was stopped. It is not reported, but it still takes
		// its share of the storages.
		bool is_timed = true;
	};
	struct MissingData {  // of what the layout assigns to a storage
		std::set<int> shards;
		std::set<int> tables;  // by stage

		bool empty() const { return shards.empty() && tables.empty(); }
	};
	// What a node pulls besides first copies, in one power epoch of it.
	struct Refill {
		uint64_t power_epoch = 0;
		// Shards' weights and stages' tables, each named by its range 0, in the order in which it pulls them.
		std::vector<protocol::ValueName> objects;
		std::vector<protocol::ValueName> missing;  // of these, those not in its storage, as last looked at
		ExpectedTransfer copies;
		double took_s = 0;  // the time in which a node could provide what it was pulling
	};
	// By provider: the bytes for each of the nodes that take from it.
	using BytesByProvider = std::map<int, double>;

	void advance_transfers();
	double take_unused_uplink_bytes(int node, double seconds);
	struct Offer {
		int provider;
		double bytes;
	};
	bool is_loading(int node) const;
	double bytes_for_each_taker(int provider, long takers, double uplink_left, double seconds) const;
	double take_in(int node, std::vector<Offer> offers, size_t max_providers, double missing_bytes, double seconds);
	void advance_pull(Pull &pull, const BytesByProvider &bytes_by_provider, double seconds);
	void advance_refill(int node, Refill &refill, const BytesByProvider &bytes_by_provider, double seconds);

	bool can_provide(int node, const Pull &pull) const;
	bool is_first_copy(const Pull &pull) const;
	const Pull *pull_of(int node) const;  // nullptr: its shard's weights are in its storage
	long count_pulls_from(int provider) const;
	void drop_pulls_of(int node);

	void update_refill(int node);
	void end_refill_if_over(int node, const std::vector<protocol::ValueName> &missing, bool has_first_copy_to_pull);
	void start_refill(int node, const std::vector<protocol::ValueName> &objects);
	MissingData missing_on(int node) const;
	std::vector<protocol::ValueName> objects_to_pull(int node) const;
	double bytes_of(const protocol::ValueName &object) const;
	const protocol::ValueName &object_expected_now(const Refill &refill) const;
	bool can_provide(int provider, int taker, const protocol::ValueName &object) const;
	bool holds_any(int node, const MissingData &missing) const;
	bool can_refill(int provider, int taker) const;
	long count_refills_from(int provider) const;
	bool is_catching_up(int node) const;

	// ---- a request that some shard is behind

	enum class RecoveryPhase { waiting, catching_up, stepping };
	struct RecoveringRequest {
		RecoveryPhase phase = RecoveryPhase::waiting;  // waiting: until every shard has a node that computes
		uint64_t since = 0;
		int32_t last_step_at_start = protocol::before_first_step;  // the last step made when the phase began
		double expected_s = 0;
	};
	void update_loaded_shards();
	void start_catching_up_if_behind(uint32_t request);
	bool is_behind(uint32_t request) const;
	void start_catching_up(uint32_t request, RecoveringRequest &recovering);
	void start_step(uint32_t request, RecoveringRequest &recovering, bool has_caught_up);
	void record_recovery_step(int node, uint32_t request, RecoveringRequest &recovering);

	// ---- a request that goes on with nothing lost: its steps of one token, in a row

	struct SteadySteps {
		uint64_t since = 0;    // when the first step ended
		uint64_t last_at = 0;  // when the last step ended
		int32_t first_step = protocol::no_step;
		int32_t last_step = protocol::no_step;
		double expected_s = 0;
	};
	void record_steady_step(uint32_t request, int32_t last_step);
	void end_steady_steps(uint32_t request);

	// ---- how long a step is due to take on the current nodes

	struct LoadedNode {
		int node;
		int shard;
	};
	struct Copies {  // under way: what they are of, and the nodes that take them in
		MissingData missing;
		std::set<int> takers;
	};
	std::vector<LoadedNode> nodes_with_loaded_shard() const;
	std::vector<int32_t> farthest_step_by_shard(uint32_t request) const;
	const RecoveryRates::Step &step_rates(uint32_t request, int32_t step) const;
	double all_stages_step_s(uint32_t request, int32_t step) const;
	double catch_up_step_s(uint32_t request, int32_t step) const;
	double with_requests_taking_turns_s(double step_s) const;
	std::vector<int> pacing_device_kinds() const;
	std::vector<double> send_count_by_stage() const;
	double min_step_beside_copies_s(const Copies &copies, double log_s, int steps_per_turn) const;
	Copies copies_under_way() const;
	bool do_table_rows_wait_for(const Copies &copies) const;

	// ---- the cores, while a request goes on

	struct CoreShare {  // a span of time, and how much of it the protocol and the kernel took
		double seconds = 0;
		double busy_s = 0;
	};
	struct CoreUse {
		uint64_t power_epoch = 0;  // as of the last second
		uint64_t last_charged_ns = 0;
		CoreShare steady;      // nothing was lost
		CoreShare recovering;  // something was lost
	};
	void count_cores(const std::set<int> &running);
	void add_busiest_core(RecoveryPart part, CoreShare CoreUse::*share);

	// ---- every second

	bool is_measuring() const { return !connected_nodes_.empty(); }
	void stop_measuring(const std::set<int> &running);
	std::map<int, uint64_t> record_failures(const std::set<int> &running);

	void add_measured_part(MeasuredPart part);
	const RecoveryRates::Storage &storage_rates_of(int node) const;
	double now_s() const { return cluster_.env.queue.now / 1e9; }

	const GroundTruth &truth_;
	const SimulatedCluster &cluster_;
	const RecoveryRates rates_;

	// As of the last second.
	std::vector<int> connected_nodes_;         // the connected nodes (empty: nothing is timed)
	std::set<int> running_;                    // the running nodes
	std::set<uint32_t> requests_to_progress_;  // those that should make progress

	std::map<int, WatchedNode> watched_nodes_;
	std::map<int, VacantShard> vacant_shards_;  // by shard
	std::vector<Pull> pulls_;
	std::map<int, Refill> refills_;  // by node
	// By node: the bytes it sent ahead of weights that its uplink has yet to carry.
	std::map<int, double> queued_uplink_bytes_;
	uint64_t advanced_until_ = 0;         // the transfers are worked out up to here (advance_transfers)
	bool is_every_shard_loaded_ = false;  // every shard has a node that has it loaded, as last looked at
	std::map<uint32_t, RecoveringRequest> recovering_;  // by request
	std::map<uint32_t, SteadySteps> steady_steps_;
	std::map<int, CoreUse> core_uses_;  // by node
};

}  // namespace simulator
