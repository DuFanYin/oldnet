// Times how a request goes on, from step to step:
// - caught_up: from when every shard has a node that computes until each has one at the last step made. It also begins
//   when a request goes on although all nodes of a shard are behind by more than the current step. Due: for each step
//   the shard furthest behind lacks, the step's time or the time to write its log, whichever is longer; one more step
//   for each stage after the first; and more while storages take in copies (expected_step_time.h).
// - resumed: from then until the last stage has made one more step. Due: a step through every stage and the head; after
//   a catch-up, the log writes that the step waits for (max_unwritten_steps steps); and with kept asks off, half a
//   round of asking on every stage (RecoveryRates::lone_value_delay_s), which is an allowance, not the exact wait.
// - steady: the steps of one token after that, until something is lost or the request ends. Due: each a step through
//   every stage and the head, and more while storages take in copies.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "protocol/base/names.h"
#include "simulator/oracle/recovery_facts.h"
#include "simulator/oracle/recovery_part.h"

namespace simulator {

class StepPace {
public:
	StepPace(const RecoveryFacts &facts, MeasuredParts &measured)
		: facts_(facts),
		  truth_(facts.truth),
		  cluster_(facts.truth.cluster),
		  measured_(measured)
	{
	}

	void on_kv_cache_step_changed(int node);
	void on_nodes_failed();
	void on_run_end();
	// While some shard has no node that computes, every request waits. Once each has one, they begin to catch up.
	void update_loaded_shards();
	void start_catching_up_if_behind();  // for each request that should make progress
	void drop_other_requests();          // than those that should make progress
	void stop_measuring();

	bool is_every_shard_loaded() const { return is_every_shard_loaded_; }  // as last looked at
	bool is_recovering() const { return !recovering_.empty() || !is_every_shard_loaded_; }
	std::vector<std::string> find_slow_parts() const;  // of those under way

private:
	// ---- a request that some shard is behind
	enum class RecoveryPhase { waiting, catching_up, stepping };
	struct RecoveringRequest {
		RecoveryPhase phase = RecoveryPhase::waiting;  // waiting: until every shard has a node that computes
		uint64_t since = 0;
		int32_t last_step_at_start = protocol::before_first_step;  // the last one made
		double expected_s = 0;
	};
	int32_t slowest_shard_step(uint32_t request) const;
	bool is_behind(uint32_t request) const;
	void start_catching_up_if_behind(uint32_t request);
	void start_catching_up(uint32_t request, RecoveringRequest &recovering);
	void start_step(uint32_t request, RecoveringRequest &recovering, bool has_caught_up);
	bool has_ended(uint32_t request, const RecoveringRequest &recovering) const;
	void record_recovery_step(int node, uint32_t request, RecoveringRequest &recovering);
	MeasuredPart measured_so_far(uint32_t request, const RecoveringRequest &recovering) const;

	// ---- a request that goes on with nothing lost: its steps of one token, in a row
	struct SteadySteps {
		uint64_t since = 0;    // the first step ended
		uint64_t last_at = 0;  // the last step ended
		int32_t first_step = protocol::no_step;
		int32_t last_step = protocol::no_step;
		double expected_s = 0;
	};
	void record_steady_step(uint32_t request, int32_t last_step);
	void end_steady_steps(uint32_t request);

	const RecoveryFacts &facts_;
	const GroundTruth &truth_;
	const SimulatedCluster &cluster_;
	MeasuredParts &measured_;

	bool is_every_shard_loaded_ = false;                // by some node, as last looked at
	std::map<uint32_t, RecoveringRequest> recovering_;  // by request
	std::map<uint32_t, SteadySteps> steady_steps_;
};

}  // namespace simulator
