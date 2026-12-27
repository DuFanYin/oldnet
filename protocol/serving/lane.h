// The lane: where a node computes requests, one at a time. Its state is nested by lifetime: the lane, a request's run,
// the KV cache, the current step. When an outer one is replaced, the inner ones are made anew, not cleared field by
// field. The request itself and its tokens belong to RequestHeaders.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "protocol/base/cached.h"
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

namespace protocol {

// ---- the KV cache, and the step computed from it
struct CurrentStep {
	int32_t step = 0;
	StepInputsOutputs inputs_outputs;  // what the step takes and gives on this shard
	int waiting_allreduce = -1;        // the all-reduce the step waits at (-1: none, the compute side works on it)
	bool is_computing() const { return waiting_allreduce < 0; }
	// How much of what the step waits for had arrived when resume_step last looked, counted in order without a gap:
	// partial sums, slices of the sum, and at the head's all-reduce the partial sums this shard gathers.
	// resume_step goes on from there.
	uint32_t arrived_partial_sum_count = 0, arrived_slice_count = 0, arrived_gathered_count = 0;
	void wait_at(int allreduce)
	{
		waiting_allreduce = allreduce;
		arrived_partial_sum_count = arrived_slice_count = arrived_gathered_count = 0;
	}
	// The all-reduce whose slices the compute side is summing (-1: none).
	int slicing_allreduce = -1;
	// At the head's all-reduce: this shard's own argmax. It comes before the gathered ones in the shard's partial
	// sum.
	std::vector<char> own_argmax;
};
// The request's KV cache on this node, for the current shard. There is one at a time, always built up from the empty
// one. When it is dropped, a new KvCacheState with a new version takes its place. The compute side's answers carry the
// version, so an answer for a dropped KV cache is recognized.
struct KvCacheState {
	explicit KvCacheState(uint32_t version = 0)
		: version(version)
	{
	}
	uint32_t version;
	// The last step it includes (no_step: there is no KV cache; before_first_step: it is empty).
	int32_t last_step = no_step;
	std::optional<CurrentStep> step;
	// Since when the compute side has had nothing to do for this KV cache: no step has started, or the step waits
	// at an all-reduce (0: it is computing). A value the run is stopped for has blocked it since then.
	uint64_t idle_since = 0;
	// The last_step for which start_log_reads has read from the logs what the next steps take.
	CacheKey<int32_t> log_read_key{ no_step };
	// The next step has all its inputs and waits for the storage (start_step).
	bool is_blocked_by_storage = false;
};

// ---- a request's run
// From when the lane is given the request until it is given another one, or none.
struct RequestRun {
	RunId id;
	RunValues values;  // the step values, and those made for other nodes
	// The state in which drop_unneeded_values last looked for values to drop.
	struct RetainKey {
		int32_t shard, kv_cache_step;
		uint64_t values_version;     // RunValues::version
		uint64_t on_demand_version;  // OnDemandValues::version
		bool operator==(const RetainKey &) const = default;
	};
	CacheKey<RetainKey> retain_key;
	KvCacheState kv_cache;
	// changes: gets the names of the values that come to be held or are dropped.
	RequestRun(const RunId &id, uint32_t version, ChangeList &changes)
		: id(id),
		  values(changes.held_changed),
		  kv_cache(version)
	{
	}

private:
	friend class Lane;  // only Lane reads and writes what follows
	// Cached from the request's logs: a step of this stage before which they hold, written, every value that all
	// nodes of the stage take alike. It only grows, because a log only grows. It says nothing about another stage.
	// first_incomplete_step starts from it, and Lane::record_backfill_start writes it.
	struct BackfillStart {
		int stage = no_stage;
		int32_t first_step = 0;
	} backfill_start_;
	// Cached: what a step takes and gives (Lane::step_inputs_outputs), for the next steps and for the steps being
	// backfilled. An entry depends on the key and the step alone; when the key changes, all entries are dropped. A
	// step takes its entry with it when it starts. Mutable, because a const query fills the cache.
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
// The lane knows nothing of datagrams, of the uplink, or of which node provides a value or asks for one. What it lacks
// is listed by name (list_run_inputs), and what arrives is stored (store_value). It reads HostedShard, writes the logs
// and the request headers, and calls the compute side and the storage.
class Lane {
public:
	// The tokens that a step's table rows are made from: those that are here, in order, and the steps whose tokens
	// are missing.
	struct RowTokens {
		std::vector<int32_t> tokens;
		std::vector<int32_t> missing_steps;
	};

	Lane(const Env &env, const Verifier &verify, const HostedShard &hosted_shard, ComputeSide &compute,
		NodeStorage &storage, Logs &logs, RequestHeaders &headers, ChangeList &changes)
		: env_(env),
		  verify_(verify),
		  hosted_shard_(hosted_shard),
		  compute_(compute),
		  storage_(storage),
		  logs_(logs),
		  request_headers_(headers),
		  changes_(changes)
	{
	}
	const Env &env() const { return env_; }
	bool is_on_shard() const { return hosted_shard_.current_shard() != no_shard; }
	int stage() const { return env_.layout.stage(hosted_shard_.current_shard()); }

	// Every method below requires a run, except:
	// - switch_request, update_record, and store_logged_value, which then does nothing;
	// - request, run, run_number, loaded_request, record, find_value, is_in_memory, is_blocked_by_storage and
	//   storage_blocked_count, which then answer as for no request.

	// ---- the request
	// Sets the request to compute from now on (nullopt: none). If it is not the current one, destroys the run and
	// makes a new one. This is the only place where a run begins or ends. Returns whether that happened.
	bool switch_request(const std::optional<RequestId> &request);
	const RequestId &request() const { return request_id_; }            // RequestId{}: none
	const RequestRun *run() const { return run_ ? &*run_ : nullptr; }   // nullptr: none
	uint32_t run_number() const { return run_ ? run_->id.number : 0; }  // 0: none
	// The request itself and its tokens (nullptr: the request itself is not in memory yet).
	const RequestHeaders::LoadedRequest *loaded_request() const
	{
		return run_ ? request_headers_.loaded_request(run_->id.request) : nullptr;
	}
	// What the node tells others of the lane, as of the last reconcile.
	const LaneRecord &record() const { return record_; }
	void update_record() { record_ = make_record(); }  // called at each reconcile
	std::string describe_waiting() const;              // one line: the request, the KV cache, the current step

	// ---- its steps
	// Does the next action, if there is one, and returns whether it did. Requires that the request itself is in
	// memory and that the current shard's weights are loaded.
	bool advance();
	// The table rows that the next step needs and that are not in memory (nullopt: none, or no step can start).
	// They are needed when the storage held no tables at the time the weights were loaded: then the compute side
	// does not read the rows itself. The caller decides where they come from: another node, or this node's storage
	// if it holds the tables by now.
	std::optional<ValueName> find_missing_rows() const;
	void drop_kv_cache();
	// Called at each reconcile: keeps KvCacheState::idle_since up to date.
	void record_idle_since(uint64_t now);
	// Whether the next step has all its inputs and waits only for the storage (start_step).
	bool is_blocked_by_storage() const { return run_ && run_->kv_cache.is_blocked_by_storage; }
	uint64_t storage_blocked_count() const { return storage_blocked_count_; }  // how many steps have waited so
	// What a step of the request takes and gives on the current shard. Cached (RequestRun::step_cache_).
	const StepInputsOutputs &step_inputs_outputs(int32_t step) const;
	RowTokens find_row_tokens(int tables_stage, int32_t step) const;  // requires loaded_request()
	// The compute side's answers. The caller first checks that an answer still belongs to the current run and KV
	// cache; for on_partial_sum and on_step_done, also to the current step.
	void on_partial_sum(int32_t step, uint32_t allreduce, std::vector<char> &&partial_sum);
	void on_sum(int32_t step, uint32_t allreduce, std::vector<char> &&sum);
	void on_stage_output(int32_t step, std::vector<char> &&hidden_state);
	void on_step_done(int32_t step, StepResult &&result);

	// ---- its values
	const std::vector<char> *find_value(const ValueName &name) const;  // nullptr: the run does not hold it
	// Whether a value is in memory. The request itself and its tokens are looked up in RequestHeaders.
	bool is_in_memory(const ValueName &name) const;
	// Whether the node has the whole value without asking another node: in memory, in a log that its next steps
	// read (can_replay), or in the request's header.
	bool has_locally(const ValueName &name) const
	{
		return find_value(name) != nullptr || can_replay(name) || request_headers_.is_in_storage(name);
	}
	// A slice, for an all-reduce done in slices: a held one, or one cut from the held whole (nullopt: neither is
	// held).
	std::optional<std::vector<char>> find_slice(const ValueName &name) const;
	// Stores a value of the lane's request, made here or received whole from another node. If the stage's log
	// records it, also puts it in the log.
	void store_value(const ValueName &name, std::vector<char> &&bytes);
	// Takes the table rows of the next step (find_missing_rows), read from the tables in this node's storage. They
	// are not logged: a replay reads them again.
	void take_own_rows(const ValueName &rows, const std::vector<char> &bytes);
	// Values made for other nodes. They stay in memory while nodes ask for them, which OnDemandValues tracks.
	// drop_on_demand_values drops the named ones (`names` is sorted), except those that a step of this node has
	// taken since.
	void store_on_demand_value(const ValueName &name, std::vector<char> &&bytes);
	void drop_on_demand_values(const std::vector<ValueName> &names);
	// Drops the step values that no coming step takes or makes (can_leave_memory).
	// - asked_head_steps: the steps whose partial sum for the head this node is to make for others
	//   (OnDemandValues::asked_head_steps). The last stage's output of such a step stays until that partial sum is
	//   made.
	// - on_demand_version: OnDemandValues::version.
	void drop_unneeded_values(const std::vector<int32_t> &asked_head_steps, uint64_t on_demand_version);

	// ---- its logs
	// How far the stage's log is complete (LaneRecord::log_progress). The call moves the log's own progress forward
	// (Log::update_progress); nothing of the lane changes.
	LogProgress log_progress() const;
	// Whether a step reads this value from a log instead of asking another node for it (spec: LogReplay, Replay).
	// One of the next fetch_ahead_steps steps takes it from others: it is the step's input, its table rows, or the
	// sum of an all-reduce. And a log of the request holds it, at the current stage or at one the node served
	// before.
	bool can_replay(const ValueName &name) const;
	// A value was read from a log, for the lane or for another node. Stores it if a next step takes it from the log
	// (can_replay) and it is not in memory yet.
	void store_logged_value(const ValueName &name, const std::vector<char> &bytes);
	// Backfilling the log (spec: LogReplay, BackfillLog). Returns the values that the stage's log lacks and that
	// the node should ask of the stage's other nodes now, for steps up to `peers_logged_through` (negative: none).
	// These are only the values that every node of the stage takes alike (shared_log_values): replay makes this
	// shard's partial sum of the handoff and the stage's output. A node backfills whenever it is on a shard and has
	// the request itself, whether or not its weights are loaded. The caller knows `peers_logged_through` from what
	// other nodes say of their logs.
	//
	// The window is `max_steps` steps, starting at the first step that is not written whole
	// (first_incomplete_step), less the steps of other logs that wait to be written. Within it, the steps whose
	// inputs the next steps ask for anyway are skipped (list_run_inputs). A step leaves the window only when it is
	// written. So the steps being fetched and those waiting for the storage are never more than `max_steps`, and a
	// busy storage stops the backfill.
	std::vector<ValueName> log_values_to_fetch(int32_t peers_logged_through, int max_steps) const;
	// Called at each reconcile, with the same `peers_logged_through`. Notes how far the storage has written the log
	// since (RequestRun::backfill_start_), so that log_values_to_fetch does not look at those steps again. This
	// changes no answer.
	void record_backfill_start(int32_t peers_logged_through);

private:
	LaneRecord make_record() const;
	// Whether it is one of the next fetch_ahead_steps steps after the KV cache's last one (false: there is no KV
	// cache).
	bool is_within_fetch_ahead(int32_t step) const;

	// ---- its steps (lane_steps.cpp)
	// At position 0, with no step in it.
	void start_empty_kv_cache() { run_->kv_cache.last_step = before_first_step; }
	bool start_step();
	// The step after the KV cache's last one. nullopt: no step can start, because one is being computed, the
	// weights are not loaded, there is no KV cache, or the last step is done.
	std::optional<int32_t> next_step_to_start() const;
	// The compute side's job for a step (nullopt: an input is still missing).
	std::optional<StepJob> make_step_job(int32_t step, const StepInputsOutputs &inputs_outputs) const;
	// The tokens of a step (empty: not here yet). Stage 0 has them from the request, a later stage from the
	// previous stage's output.
	std::vector<int32_t> step_tokens(int32_t step) const;
	bool resume_step();
	bool make_own_head_partial_sum(const Allreduce &head);
	bool resume_sliced_step(const Allreduce &allreduce);
	void resume_with(AllreduceInput &&input);

	// ---- its values
	// Whether a value may be dropped from memory. Memory keeps what the next steps take and make
	// (Graph::belongs_in_memory), and the input of a partial sum for the head that is being made for another node.
	// Anything else is in the logs. Bytes not yet written stay alive with the storage (NodeStorage::append_log).
	bool can_leave_memory(const std::vector<int32_t> &asked_head_steps, const ValueName &name,
		const RunValues::HeldValue &value) const;

	// ---- its logs (lane_replay.cpp)
	LogId own_log_id() const { return LogId{ request_id_, stage() }; }  // of the current request and stage
	bool start_log_reads();                                             // returns whether it started a read
	// What start_log_reads should read now: values in a log that are neither in memory nor being read.
	std::vector<ValueName> values_to_read() const;
	// How many steps wait for the storage: steps with a value that was put in a log and is not written, counted
	// once per log. In the current log only the steps before `own_log_before` count: later ones are backfilled
	// ahead, or are the inputs of the step about to start. In the other logs, of stages the node left or of earlier
	// requests, every step counts.
	int count_unwritten_steps(int32_t own_log_before) const;
	// The values of a step that every node of the stage takes from others, or sums, and logs alike: the input and
	// the sums.
	std::vector<ValueName> shared_log_values(const StepInputsOutputs &inputs_outputs) const;
	// The first step for which the request's logs do not hold, written, all of shared_log_values.
	int32_t first_incomplete_step() const;
	// Whether `peers_logged_through` is past the steps whose inputs the next steps ask for anyway
	// (list_run_inputs).
	bool should_backfill(int32_t peers_logged_through) const;
	int32_t last_fetch_ahead_step() const;  // the last of those steps (before_first_step: none)

	const Env &env_;
	const Verifier &verify_;
	const HostedShard &hosted_shard_;
	ComputeSide &compute_;
	NodeStorage &storage_;
	Logs &logs_;
	RequestHeaders &request_headers_;
	ChangeList &changes_;  // gets the values the run comes to hold, stores and drops

	// Counters that tell the runs apart, and their KV caches.
	uint32_t run_counter_ = 0;
	uint32_t version_counter_ = 0;
	uint64_t storage_blocked_count_ = 0;
	RequestId request_id_;
	std::optional<RequestRun> run_;  // created and destroyed by switch_request alone
	LaneRecord record_;
};

// ---- memory budget of a run
// The most bytes that a request's values take on a node, in three parts: per layer of the stage, for the all-reduce
// that the layer with the per-layer embedding (PLE) has besides, and the rest.
// - whole_: values held whole, of all the steps that max_steps_in_memory counts.
// - current_step_: the current step's partial sums, and what is arriving for it in pieces.
struct RunValuesBudget {
	uint64_t whole_per_layer = 0, whole_ple = 0, whole_rest = 0, current_step_per_layer = 0, current_step_ple = 0,
		 current_step_rest = 0;
	uint64_t bytes_on_stage(uint64_t layers, bool ple) const
	{
		return layers * (whole_per_layer + current_step_per_layer) + (ple ? whole_ple + current_step_ple : 0) +
			whole_rest + current_step_rest;
	}
};
// The budget of one step's values, as its log holds them: the whole_ fields alone. tokens: the most tokens of a step (a
// prompt chunk's).
RunValuesBudget step_values_budget(const Layout &layout, int tokens, const BytesPerToken &bytes_per_token);
// The most steps whose values a node holds whole:
// - the steps that its KV cache passes next, the current one included (Graph::belongs_in_memory);
// - the computed steps that are not yet written (max_unwritten_steps);
// - the steps being backfilled, less those that wait to be written in other logs (Lane::log_values_to_fetch): after a
//   change of request or stage, the previous log's steps may still be waiting.
inline int max_steps_in_memory(const Link &link)
{
	const int max_backfill_steps = link.max_providers();  // as find_log_backfill has it
	return fetch_ahead_steps + max_unwritten_steps + max_backfill_steps;
}
RunValuesBudget max_run_values(
	const Layout &layout, const GroupConfig &group_config, int tokens, const BytesPerToken &bytes_per_token);

}  // namespace protocol
