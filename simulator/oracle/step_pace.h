// Times how a request goes on, from step to step:
// - caught_up: from when every shard has a node that computes until each has one at the last step made. It also begins
//   when a request goes on although all nodes of a shard are behind by more than the current step. Due: catch_up_s
//   (expected_catch_up.h).
// - resumed: from then until the last stage has made one more step. Due: a step through every stage and the head; after
//   a catch-up, the log writes that the step waits for (max_unwritten_steps steps); and with kept asks off, half a
//   round of asking on every stage (RecoveryRates::lone_value_delay_s), which is an allowance, not the exact wait.
//   Either begins again when a node is lost: it is due what the nodes that are left take.
// - steady: the steps of one token after that, until something is lost or the request ends. Due: each a step through
//   every stage and the head, and more while storages take in copies.
// - prompt: the chunks of the prompt, until something is lost or the last one is made, which gives the first token.
//   They go through the stages one behind the other, so each is due a step on the slowest stage. They count from the
//   request's start, or from the end of a catch-up, and the first is due a step through every stage; at the start, the
//   request's way to the nodes too. If a node is lost and no shard with it, nobody can say when the others have
//   noticed. Then they count from the first one that no stage had begun before.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "common/time.h"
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
	void start_new_requests();           // of those that should make progress
	void stop_measuring();

	bool is_every_shard_loaded() const { return is_every_shard_loaded_; }  // as last looked at
	bool is_recovering() const { return !recovering_.empty() || !is_every_shard_loaded_; }
	std::vector<std::string> find_slow_parts() const;  // of those under way

private:
	// ---- a request that some shard is behind
	enum class RecoveryPhase { waiting, catching_up, stepping };
	struct RecoveringRequest {
		RecoveryPhase phase = RecoveryPhase::waiting;  // waiting: until every shard has a node that computes
		Time since;
		int32_t last_step_at_start = protocol::before_first_step;  // the last one made
		double expected_s = 0;
	};
	int32_t slowest_shard_step(uint32_t request) const;
	bool is_behind(uint32_t request) const;
	void start_catching_up_if_behind(uint32_t request);
	void start_catching_up(uint32_t request, RecoveringRequest &recovering);
	void start_step(uint32_t request, RecoveringRequest &recovering);
	bool has_ended(uint32_t request, const RecoveringRequest &recovering) const;
	void record_recovery_step(int node, uint32_t request, RecoveringRequest &recovering);
	MeasuredPart measured_so_far(uint32_t request, const RecoveringRequest &recovering) const;

	// ---- a request that goes on with nothing lost: its steps in a row, the prompt's or those of one token
	struct StepsInARow {
		RecoveryPart part = RecoveryPart::steady;  // or prompt
		Time since;
		Time last_at = {};                       // the last step ended
		int32_t first_step = protocol::no_step;  // the last one made at `since`
		int32_t last_step = protocol::no_step;
		double expected_s = 0;
		int min_count = 1;  // fewer say too little about the pace
	};
	void start_request(uint32_t request);
	void start_row_after(uint32_t request, int32_t step);
	void go_on_after_recovery(uint32_t request, const RecoveringRequest &recovering);
	void record_step(uint32_t request, int32_t last_step);
	void end_row(uint32_t request);

	const RecoveryFacts &facts_;
	const GroundTruth &truth_;
	const SimulatedCluster &cluster_;
	MeasuredParts &measured_;

	bool is_every_shard_loaded_ = false;                // by some node, as last looked at
	std::map<uint32_t, RecoveringRequest> recovering_;  // by request
	std::map<uint32_t, StepsInARow> rows_;
	std::map<uint32_t, int32_t> begun_chunks_;  // by request without a row: the last that a stage may have begun
	Time last_step_at_;                         // of any request
	Time last_failed_at_;                       // a node, as last looked at
	Time last_idle_at_;                         // the last second in which no request should have made progress
};

}  // namespace simulator
