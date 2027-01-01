// The lane: where a node computes requests, one at a time. Its state is nested by lifetime: a request's run, its KV
// cache, the current step. When an outer one is replaced, the inner ones are made anew. The request itself and its
// tokens are in RequestHeaders.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/change_list.h"
#include "protocol/base/env.h"
#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/request_steps.h"
#include "protocol/base/settings.h"
#include "protocol/io/compute.h"
#include "protocol/io/storage.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/log.h"
#include "protocol/serving/request_headers.h"
#include "protocol/serving/run_values.h"
#include "protocol/serving/stored_objects.h"

namespace protocol {

// ---- the KV cache, and the step computed from it
struct CurrentStep {
	int32_t step = 0;
	StepInputsOutputs inputs_outputs;  // what the step takes and gives on this shard
	// A wait at an all-reduce. The counts say how many of the values that the step waits for had arrived, in order
	// without a gap, when resume_step last looked: partial sums, slices of the sum, and at the head's all-reduce
	// the partial sums that this shard gathers. The next look goes on from there, because none of them is dropped
	// while the step needs it (Graph::belongs_in_memory).
	struct Wait {
		uint8_t allreduce = 0;
		size_t arrived_partial_sum_count = 0, arrived_gathered_count = 0;
		int arrived_slice_count = 0;
	};
	std::optional<Wait> wait;  // nullopt: the step waits at none, the compute side works on it
	bool is_computing() const { return !wait; }
	// the all-reduce the step waits at (nullopt: none)
	std::optional<uint8_t> waiting_allreduce() const
	{
		return wait ? std::optional(wait->allreduce) : std::nullopt;
	}
	void wait_at(uint8_t allreduce) { wait = Wait{ .allreduce = allreduce }; }
	// The all-reduce whose slices the compute side is summing (nullopt: none).
	std::optional<uint8_t> slicing_allreduce;
	// At the head's all-reduce: this shard's own argmax, which its partial sum begins with.
	std::vector<char> own_argmax;
};
// The run's KV cache, for the current shard. When it is dropped, a new KvCacheState with a new version takes its place.
// The compute side's answers carry the version, so an answer for a dropped one is recognized.
struct KvCacheState {
	uint32_t version = 0;
	// The last step it includes (no_step: there is no KV cache; before_first_step: it is empty).
	int32_t last_step = no_step;
	// What the compute side does with it: nothing, a step, or the install of a snapshot, during which no step
	// starts.
	struct BetweenSteps {};
	struct Installing {
		int32_t step = no_step;  // the snapshot's
	};
	std::variant<BetweenSteps, CurrentStep, Installing> activity = {};
	bool is_between_steps() const { return std::holds_alternative<BetweenSteps>(activity); }
	const CurrentStep *step() const { return std::get_if<CurrentStep>(&activity); }  // nullptr: none
	CurrentStep *step() { return std::get_if<CurrentStep>(&activity); }
	std::optional<int32_t> installing_step() const  // of the snapshot being installed
	{
		const Installing *installing = std::get_if<Installing>(&activity);
		return installing ? std::optional(installing->step) : std::nullopt;
	}
	// Since when the compute side has had nothing to do for this KV cache: no step has started, or the step waits
	// at an all-reduce. nullopt: record_idle_since has not seen it idle since the KV cache was made or last
	// computed. Whether it is computing now is said by CurrentStep::is_computing.
	std::optional<Time> idle_since = {};
	// The last_step for which start_log_reads has read what the next steps take.
	CacheKey<int32_t> log_read_key{ no_step };
	// The next step has all its inputs and waits for the storage (max_unwritten_steps).
	bool is_blocked_by_storage = false;
	int32_t installed_step = no_step;  // of the last snapshot installed (no_step: none)
};

// ---- a request's run
// From when the lane is given the request until it is given another one, or none. Lane::switch_request alone makes one,
// and Lane::run gives it only while there is one: whatever needs a request that is being computed is a method here.
//
// It computes the request from the values it is given (put_value). It does not know which node provides a value or asks
// for one: what it lacks is listed by name (list_run_inputs, log_values_to_fetch).
class RequestRun {
public:
	// What a step's table rows are made from: the tokens that are here, in order, and the steps whose tokens are
	// missing.
	struct RowTokens {
		std::vector<int32_t> tokens;
		std::vector<int32_t> missing_steps;
	};

	// kv_cache_version: of its first KV cache. storage_blocked_count: the lane's, over all runs.
	RequestRun(const RunId &id, uint32_t kv_cache_version, const Env &env, const Verifier &verify,
		const HostedShard &hosted_shard, ComputeSide &compute, NodeStorage &storage, Logs &logs,
		RequestHeaders &headers, const StoredObjects &stored_objects, ChangeList &changes,
		uint64_t &storage_blocked_count);

	const RunId &id() const { return id_; }
	const RequestId &request() const { return id_.request; }
	const RunValues &values() const { return values_; }  // the step values, and those produced for other nodes
	const KvCacheState &kv_cache() const { return kv_cache_; }
	const Env &env() const { return env_; }
	bool is_on_shard() const { return hosted_shard_.current_shard() != no_shard; }
	// Requires is_on_shard().
	int32_t stage() const { return env_.layout.stage(hosted_shard_.current_shard()); }
	// The request itself and its tokens (nullptr: the request itself is not in memory yet).
	const RequestHeaders::LoadedRequest *loaded_request() const
	{
		return request_headers_.loaded_request(id_.request);
	}
	std::string describe_waiting() const;  // one line: the request, the KV cache, the current step

	// ---- its steps
	// Does the next action, if there is one, and returns whether it did. Requires that the request itself is in
	// memory and that the current shard's weights are loaded.
	bool advance();
	// The table rows that the next step takes and that are not in memory (nullopt: none, or no step can start). A
	// step takes them only if the storage lacked the tables when the weights were loaded
	// (HostedShard::storage_diff_for_steps).
	std::optional<ValueName> find_missing_rows() const;
	// Keeps KvCacheState::idle_since up to date. Called at each reconcile, which follows every answer of the
	// compute side, so that no stop is missed.
	void record_idle_since(Time now);
	// What a step of the request takes and gives on the current shard. Requires the request itself and a current
	// shard. The result is valid until the next call.
	const StepInputsOutputs &step_inputs_outputs(int32_t step) const;
	RowTokens find_row_tokens(int32_t tables_stage, int32_t step) const;  // requires loaded_request()
	// The compute side's answers. The caller first checks that an answer still belongs to this run and its KV
	// cache; for on_partial_sum and on_step_done, also to the current step.
	void on_partial_sum(int32_t step, uint8_t allreduce, std::vector<char> &&partial_sum);
	void on_sum(int32_t step, uint8_t allreduce, std::vector<char> &&sum);
	void on_slice_sum(int32_t step, uint8_t allreduce, int slice, std::vector<char> &&sum);
	void on_stage_output(int32_t step, std::vector<char> &&hidden_state);
	void on_step_done(int32_t step, const StepResult &result);
	// The compute side installed the snapshot of `step`, or could not (ok is false): the KV cache is then as it
	// was. The caller first checks that the answer is of this run's KV cache.
	void on_kv_cache_loaded(int32_t step, bool ok);

	// ---- its values
	// nullptr: the run does not hold it. The request itself and its tokens are not the run's: RequestHeaders has
	// them.
	const std::vector<char> *find_value(const ValueName &name) const { return values_.find_bytes(name); }
	// Whether the value need not be asked of another node: it is in memory, a next step reads it from a log
	// (can_replay), or it is in the request's header.
	bool has_locally(const ValueName &name) const
	{
		return find_value(name) != nullptr || can_replay(name) || request_headers_.is_in_storage(name);
	}
	// A slice: a held one, or one cut from the held whole (nullopt: neither is held).
	std::optional<std::vector<char>> find_slice(const ValueName &name) const;
	// Stores a value of the run's request, produced here, received or read from a log. If the stage's log records
	// it, also puts it there. A malformed stage output is dropped: whoever reads a stored one relies on its form.
	void put_value(const ValueName &name, std::vector<char> &&bytes);
	// Takes the table rows of the next step (find_missing_rows), read from the tables in this node's storage. They
	// are not logged: a replay reads them again.
	void take_own_rows(const ValueName &rows, const std::vector<char> &bytes);
	// Values produced for other nodes, which stay in memory until they are dropped here: OnDemandValues says when.
	// `names` is sorted. A value that a step of this node has stored since is not dropped.
	void put_on_demand_value(const ValueName &name, std::vector<char> &&bytes);
	void drop_on_demand_values(const std::vector<ValueName> &names);
	// Drops the step values that no coming step takes or produces (can_drop_step_value). The last stage's output of
	// an asked head step stays, because this node is to produce a partial sum for the head from it.
	// asked_head_steps, on_demand_version: as OnDemandValues has them.
	void drop_unneeded_values(const std::vector<int32_t> &asked_head_steps, uint64_t on_demand_version);

	// ---- its logs
	// How far the node's logs have the stage's values without a gap (Logs::update_progress).
	LogProgress log_progress() const;
	// How far the node has the log of a stage it is not on (before_first_step: no step of it). Both require the
	// request itself.
	int32_t other_stage_logged_through(int32_t stage) const;
	// By step, the values of that log that every node of its stage has alike (Graph::shared_log_values).
	LoggedNamesByStep shared_log_names(int32_t stage) const;
	// Whether a step reads this value from a log instead of asking another node for it (spec/decisions/log-replay:
	// Replay). One of the next fetch_ahead_steps steps takes it from others: it is the step's input, its table
	// rows, or the sum of an all-reduce. And a log of the request holds it, at the current stage or at one the node
	// served before.
	bool can_replay(const ValueName &name) const;
	// A value was read from a log, for the run or for another node. Stores it if a next step takes it from the log
	// (can_replay) and it is not in memory yet.
	void put_logged_value(const ValueName &name, const std::vector<char> &bytes);
	// Backfill (spec/decisions/log-replay: BackfillLog): the values that the stage's log lacks and that the node
	// should ask of the stage's other nodes now, for steps up to `peers_logged_through`, which those nodes' logs
	// have (negative: none). Only what every node of the stage logs alike (Graph::shared_log_values): replay
	// produces the rest. It needs a shard and the request itself, but no weights.
	//
	// Up to install_target the stage's output is backfilled too: no step produces it here once the snapshot is
	// installed.
	//
	// The steps are at most `max_steps`, from the first that is not written whole (first_incomplete_step), less the
	// steps that wait to be written, of other logs and of this one behind them. A step counts until it is written,
	// so a slow storage stops the backfill, and max_steps_in_memory holds. The steps whose inputs the run asks for
	// anyway are left out (list_run_inputs), but not if the request waits for this node (is_waited_for): then the
	// steps next to its KV cache are the most urgent of the backfill.
	std::vector<ValueName> log_values_to_fetch(
		int32_t peers_logged_through, int max_steps, bool is_waited_for) const;
	// Whether the backfill is not done, even if it asks for nothing until the storage has written more.
	bool lacks_log_values(int32_t peers_logged_through, int max_steps) const;

private:
	friend class Lane;  // replaces the KV cache (Lane::drop_kv_cache) and reads the record (Lane::update_record)

	// What the node tells others of the lane while it computes this request.
	LaneRecord make_record() const;
	// Whether it is one of the next fetch_ahead_steps steps after the KV cache's last one (false without a KV
	// cache).
	bool is_within_fetch_ahead(int32_t step) const;

	// ---- its steps (lane_steps.cpp)
	void start_empty_kv_cache() { kv_cache_.last_step = before_first_step; }
	// Installs the latest snapshot of the request on this shard that the storage holds and that is past the KV
	// cache, if the stage's log is whole through its step in both counts (LogProgress) and, on the last stage, the
	// header has the tokens up to there: from then on the node is asked for every value of those steps, and can
	// compute none of them again (spec/decisions/log-replay: InstallSnapshot). Returns whether it began to.
	bool install_snapshot();
	// The step of the latest snapshot past the KV cache that the storage holds or pulls (no_step: none).
	int32_t install_target() const;
	bool start_step();
	// The step after the KV cache's last one. nullopt: a step is being computed, the weights are not loaded, there
	// is no KV cache, or the last step is done.
	std::optional<int32_t> next_step_to_start() const;
	// nullopt: an input is still missing
	std::optional<StepJob> make_step_job(int32_t step, const StepInputsOutputs &inputs_outputs) const;
	// empty: not here yet
	std::vector<int32_t> step_tokens(int32_t step) const;
	bool resume_step();
	// Produces this shard's partial sum of the head's all-reduce, once all those that it gathers are here. Returns
	// whether it is produced.
	bool produce_own_head_partial_sum(const Allreduce &head);
	bool resume_sliced_step(const Allreduce &allreduce);
	void resume_with(AllreduceInput &&input);

	// ---- its values
	// Whether a value may be dropped from memory. False for what the next steps take and produce
	// (Graph::belongs_in_memory), for the input of a partial sum for the head that another node has asked for, and
	// for a value produced for other nodes, which drop_on_demand_values drops.
	bool can_drop_step_value(const std::vector<int32_t> &asked_head_steps, const ValueName &name,
		const RunValues::HeldValue &value) const;

	// ---- its logs (lane_replay.cpp)
	LogId own_log_id() const { return LogId{ id_.request, stage() }; }  // of its request and the current stage
	bool start_log_reads();                                             // returns whether it started a read
	// What start_log_reads should read now: values in a log that are neither in memory nor being read.
	std::vector<ValueName> values_to_read() const;
	// Whether the storage is too far behind for the run to begin `step` (max_unwritten_steps): how many steps have
	// a value put for them (LoggedFor::step) that is not written, counted once in each log. In the current log only
	// the steps before this one count: the later ones have their inputs already.
	bool is_storage_behind(int32_t step) const;
	// Steps with an unwritten value, backfill included, counted once in each log.
	std::set<int32_t> unwritten_steps_of_own_log() const;
	int count_unwritten_steps_of_other_logs() const;
	// Notes whether the run waits for the storage, for the report. Returns is_behind.
	bool waits_for_storage(bool is_behind);
	// Of Graph::shared_log_values, what replaying the step takes, or installing a snapshot of step `target`.
	std::vector<ValueName> values_to_backfill(int32_t step, int32_t target) const;
	// The first step for which the request's logs do not hold, written, all of values_to_backfill.
	int32_t first_incomplete_step() const;
	// Whether `peers_logged_through` is past the steps whose inputs the run asks for anyway
	// (last_fetch_ahead_step).
	bool should_backfill(int32_t peers_logged_through) const;
	int32_t last_fetch_ahead_step() const;                         // before_first_step: it asks for none yet
	int32_t last_logged_step(int32_t peers_logged_through) const;  // no later than the request's last
	// What the logs lack of the steps before end_step, less what the run asks for anyway: the inputs of the steps
	// through asked_anyway_through.
	std::vector<ValueName> log_values_lacking(
		int32_t first_step, int32_t end_step, int32_t asked_anyway_through) const;

	const Env &env_;
	const Verifier &verify_;
	const HostedShard &hosted_shard_;
	ComputeSide &compute_;
	NodeStorage &storage_;
	Logs &logs_;
	RequestHeaders &request_headers_;
	const StoredObjects &stored_objects_;
	ChangeList &changes_;              // gets the values the run comes to hold, stores and drops
	uint64_t &storage_blocked_count_;  // Lane::storage_blocked_count

	RunId id_;
	RunValues values_;
	// What decides which values can be dropped (can_drop_step_value). While it is the same, drop_unneeded_values
	// does not look again.
	struct RetainKey {
		int32_t shard, kv_cache_step;
		uint64_t values_version;     // RunValues::version
		uint64_t on_demand_version;  // OnDemandValues::version
		bool operator==(const RetainKey &) const = default;
	};
	CacheKey<RetainKey> retain_key_;
	KvCacheState kv_cache_;
	// Where first_incomplete_step begins at this stage, as it last found: the logs hold, written, all it looks for
	// in the steps before first_step. This stays true while it looks for the same, because nothing is ever taken
	// out of a log.
	struct BackfillStart {
		int32_t stage = no_stage;
		int32_t first_step = 0;
		int32_t install_target = no_step;  // what it was when this was noted
	};
	mutable BackfillStart backfill_start_;
	// The cache of step_inputs_outputs. An entry depends on this key and its step alone. A step takes its entry
	// with it when it starts.
	struct StepCacheKey {
		int32_t shard;
		uint32_t load_epoch;       // HostedShard::load_epoch
		uint64_t storage_version;  // HostedShard::storage_version
		bool operator==(const StepCacheKey &) const = default;
	};
	mutable CacheKey<StepCacheKey> step_cache_key_;
	mutable std::map<int32_t, StepInputsOutputs> step_cache_;  // by step
};

// ---- the lane
// Which request the node computes, and the run of it. What a run does is in RequestRun; here is what holds without one.
class Lane {
public:
	Lane(const Env &env, const Verifier &verify, const HostedShard &hosted_shard, ComputeSide &compute,
		NodeStorage &storage, Logs &logs, RequestHeaders &headers, const StoredObjects &stored_objects,
		ChangeList &changes);

	// Sets the request to compute from now on (nullopt: none). If it is not the current one, the run ends and a new
	// one begins: this is the only place where either happens. Returns whether it did.
	bool switch_request(const std::optional<RequestId> &request);
	const RequestId &request() const { return request_id_; }  // RequestId{}: none
	RequestRun *run() { return run_ ? &*run_ : nullptr; }     // nullptr: none
	const RequestRun *run() const { return run_ ? &*run_ : nullptr; }
	uint32_t run_number() const { return run_ ? run_->id().number : 0; }  // 0: none
	// The request itself and its tokens (nullptr: there is no run, or the request itself is not in memory yet).
	const RequestHeaders::LoadedRequest *loaded_request() const { return run_ ? run_->loaded_request() : nullptr; }
	// What the node tells others of the lane, as of the last update_record.
	const LaneRecord &record() const { return record_; }
	void update_record() { record_ = run_ ? run_->make_record() : LaneRecord{}; }
	// Must come before the node leaves the shard or loads weights. The run, if there is one, then starts an empty
	// KV cache (RequestRun::advance), and the steps that the stage's log has are replayed.
	void drop_kv_cache();
	bool is_blocked_by_storage() const { return run_ && run_->kv_cache().is_blocked_by_storage; }
	// How often a step began to wait for the storage, over all runs (KvCacheState::is_blocked_by_storage).
	uint64_t storage_blocked_count() const { return storage_blocked_count_; }
	// Whether the run holds the value in memory: one of its own, or the request itself or a token of it. False
	// without a run.
	bool is_in_memory(const ValueName &name) const;

private:
	const Env &env_;
	const Verifier &verify_;
	const HostedShard &hosted_shard_;
	ComputeSide &compute_;
	NodeStorage &storage_;
	Logs &logs_;
	RequestHeaders &request_headers_;
	const StoredObjects &stored_objects_;
	ChangeList &changes_;

	// The last RunId::number and KvCacheState::version given out.
	uint32_t run_counter_ = 0;
	uint32_t version_counter_ = 0;
	uint64_t storage_blocked_count_ = 0;
	RequestId request_id_;
	std::optional<RequestRun> run_;
	LaneRecord record_;
};

// ---- memory budget of a run
// The most bytes that a request's values take on a node: per layer of the stage; for the all-reduce that the layer with
// the per-layer embedding (PLE) has besides; and the rest.
// - whole_: values held whole, of all the steps that max_steps_in_memory counts.
// - current_step_: the current step's partial sums, and what is arriving for it in pieces.
struct RunValuesBudget {
	uint64_t whole_per_layer = 0, whole_ple = 0, whole_rest = 0, current_step_per_layer = 0, current_step_ple = 0,
		 current_step_rest = 0;
	uint64_t bytes_on_stage(uint64_t layers, bool has_ple) const
	{
		return layers * (whole_per_layer + current_step_per_layer) +
			(has_ple ? whole_ple + current_step_ple : 0) + whole_rest + current_step_rest;
	}
};
// The budget of one step's values, as its log holds them: the whole_ fields alone. tokens: the most tokens of a step (a
// prompt chunk's).
RunValuesBudget step_values_budget(const Layout &layout, int tokens, const BytesPerToken &bytes_per_token);
// The most steps whose values a node holds whole:
// - the steps that its KV cache passes next, the current one included (Graph::belongs_in_memory);
// - the computed steps that are not yet written (max_unwritten_steps);
// - the steps being backfilled, with those of other logs that wait to be written (RequestRun::log_values_to_fetch).
inline int max_steps_in_memory(const Link &link)
{
	const int max_backfill_steps = link.max_providers();  // as find_log_backfill has it
	return fetch_ahead_steps + max_unwritten_steps + max_backfill_steps;
}
RunValuesBudget max_run_values(
	const Layout &layout, const GroupConfig &group_config, int tokens, const BytesPerToken &bytes_per_token);

}  // namespace protocol
