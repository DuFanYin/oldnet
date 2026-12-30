// Times how a request goes on, from step to step:
// - caught_up: from when every shard has a node that computes until each has one at the last step made, or until the
//   request has made its last step: its nodes drop their KV caches with that one. It also begins when a request goes
//   on although all nodes of a shard are behind by more than the current step. Due: catch_up_s
//   (expected_catch_up.h); and before it, if nodes compute a later request, the time until they go over to this one.
// - resumed: from then until the last stage has made one more step. Due: a step through every stage and the head, by
//   its schedule, which after a catch-up waits for a log that is still to be written; and with kept asks off, half a
//   round of asking on every stage (RecoveryRates::lone_value_delay_s), which is an allowance, not the exact wait.
//   Either begins again when a node is lost: it is due what the nodes that are left take.
//   In both, a step that meets an outage of a link may take longest_outage_s more, and so may a row of steps below.
// - steady: the steps of one token after that or after the prompt, until something is lost or the request ends. Due:
//   by their schedule (step_schedule.h), and more while storages take in copies.
// - prompt: the chunks of the prompt, until something is lost or the last one is made, which gives the first token.
//   They are due by their schedule too. They count from the request's start, or from the end of a catch-up; at the
//   start, the request's way to the nodes is due too. If a node is lost and no shard with it, nobody can say when the
//   others have noticed. Then they count from the first one that no stage had begun before.
// A row counts through its last step: one that was under way when something was lost, or when the run ended, is not
// in it.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "common/time.h"
#include "protocol/base/names.h"
#include "simulator/oracle/recovery_facts.h"
#include "simulator/oracle/recovery_part.h"
#include "simulator/oracle/step_schedule.h"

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
	void on_nodes_failed(Time failed);  // the last of them
	void on_run_end();
	// While some shard has no node that computes, every request waits. Once each has one, they begin to catch up.
	// changed_at: when the nodes came to be as they are.
	void update_loaded_shards(Time changed_at);
	void start_catching_up_if_behind();  // for each request that should make progress
	// Drops the requests that should not make progress. They were over by now, but not yet at looked_at: a recovery
	// that this cuts short is held to what it had taken by then.
	void drop_other_requests(Time looked_at);
	void start_new_requests();  // of those that should make progress
	void stop_measuring();

	bool is_every_shard_loaded() const { return is_every_shard_loaded_; }  // as last looked at
	bool is_recovering() const { return !recovering_.empty() || !is_every_shard_loaded_; }
	std::vector<MeasuredPart> parts_under_way() const;  // each as measured so far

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
	bool has_step_left(uint32_t request) const;  // to make
	bool is_behind(uint32_t request) const;
	void start_catching_up_if_behind(uint32_t request);
	void start_catching_up(uint32_t request, RecoveringRequest &recovering);
	double asked_in_vain_s() const;
	double later_request_kept_s(uint32_t request) const;
	void start_step(uint32_t request, RecoveringRequest &recovering);
	void cut_short(uint32_t request, RecoveringRequest &recovering, Time until, const std::string &reason);
	bool has_ended(uint32_t request, const RecoveringRequest &recovering) const;
	void record_recovery_step(int node, uint32_t request, RecoveringRequest &recovering);
	MeasuredPart measured_until(Time until, uint32_t request, const RecoveringRequest &recovering) const;

	// ---- a request that goes on with nothing lost: its steps in a row, the prompt's or those of one token
	struct StepsInARow {
		RecoveryPart part = RecoveryPart::steady;  // or prompt
		Time since;
		Time last_at = {};                       // the last step ended
		int32_t first_step = protocol::no_step;  // the last one made at `since`
		int32_t last_step = protocol::no_step;
		double expected_s = 0;
		StepSchedule schedule;  // through last_step
		int min_count = 1;      // fewer say too little about the pace
	};
	void start_request(uint32_t request);
	void start_row_after(uint32_t request, int32_t step);
	void go_on_after_recovery(uint32_t request, const RecoveringRequest &recovering);
	void record_step(uint32_t request, int32_t last_step);
	void end_row(uint32_t request);  // it counts through its last step
	MeasuredPart measured_until(Time until, uint32_t request, const StepsInARow &row) const;

	const RecoveryFacts &facts_;
	const GroundTruth &truth_;
	const SimulatedCluster &cluster_;
	MeasuredParts &measured_;

	bool is_every_shard_loaded_ = false;                // by some node, as last looked at
	std::map<uint32_t, RecoveringRequest> recovering_;  // by request
	std::map<uint32_t, StepsInARow> rows_;
	std::map<uint32_t, int32_t> begun_chunks_;  // by request without a row: the last that a stage may have begun
	Time last_step_at_;                         // of any request: a row's, or the one that ended a recovery
	Time last_failed_at_;                       // a node, as last looked at
	Time last_idle_at_;                         // the last second in which no request should have made progress
};

}  // namespace simulator
