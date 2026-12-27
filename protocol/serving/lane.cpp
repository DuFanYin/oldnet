// The lane: its request, its values, how far its stage's log is, and its memory budget. lane_steps.cpp has the steps
// and the compute side's answers; lane_replay.cpp has replay and backfill.
#include "protocol/serving/lane.h"

#include <algorithm>
#include <format>

#include "protocol/base/formats.h"
#include "protocol/base/reduce.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// ---- the request and its run

bool Lane::switch_request(const std::optional<RequestId> &request)
{
	const RequestId next = request.value_or(RequestId{});
	if (next == request_id_)
		return false;
	if (run_) {
		// the KV cache first, since the compute side finds it by its run; then the run, with all its other work
		drop_kv_cache();
		compute_.end_run(run_->id.number);
		run_.reset();
	}
	record_ = LaneRecord{};
	request_id_ = next;
	if (request)
		run_.emplace(RunId{ ++run_counter_, request_id_ }, ++version_counter_, changes_);
	request_headers_.load_request(request);
	return true;
}

bool Lane::advance()
{
	if (run_->kv_cache.last_step == no_step) {
		start_empty_kv_cache();
		return true;
	}
	if (start_log_reads())  // spec: LogReplay, Replay
		return true;
	if (resume_step())
		return true;
	return start_step();  // spec: LogReplay, TakeInput and FinishStep
}

// Called when the node leaves the shard, loads weights or is given another request, or when the compute side has lost
// the KV cache. What was made with it stays in the stage's log.
void Lane::drop_kv_cache()
{
	compute_.drop_kv_cache(run_->id.number);
	run_->kv_cache = KvCacheState(++version_counter_);
}

// Looking once per reconcile is enough. The compute side answers through an input of its own, and the node reconciles
// after it, so no stop is missed.
void Lane::record_idle_since(uint64_t now)
{
	KvCacheState &kv_cache = run_->kv_cache;
	if (kv_cache.step && kv_cache.step->is_computing())
		kv_cache.idle_since = 0;
	else if (kv_cache.idle_since == 0)
		kv_cache.idle_since = now;
}

bool Lane::is_within_fetch_ahead(int32_t step) const
{
	const int32_t last = run_->kv_cache.last_step;
	return last != no_step && step > last && step <= last + fetch_ahead_steps;
}

// ---- what the node tells others of the lane

// Which step values the node holds, others judge by log_progress alone (Graph::holds): the values of the current step
// count only once they are in the stage's log.
LaneRecord Lane::make_record() const
{
	LaneRecord lane_record;
	if (!run_)
		return lane_record;
	const KvCacheState &kv_cache = run_->kv_cache;
	lane_record.first_missing_token_step = request_headers_.first_missing_token_step(request_id_);
	lane_record.has_request = request_headers_.is_in_storage(request_name(request_id_));
	lane_record.kv_cache_step = kv_cache.last_step;
	lane_record.log_progress = log_progress();
	if (kv_cache.step)
		lane_record.computing_step = kv_cache.step->step;
	return lane_record;
}

std::string Lane::describe_waiting() const
{
	const KvCacheState &kv_cache = run_->kv_cache;
	std::string line = std::format("; request {}: cache {}", request_id_.str(), kv_cache.last_step);
	if (const RequestHeaders::LoadedRequest *request = loaded_request(); request && !request->tokens.empty()) {
		const auto &tokens = request->tokens;
		const int32_t first = tokens.begin()->first, last = tokens.rbegin()->first;
		line += std::format(", tokens of steps {} to {} ({})", first, last, tokens.size());
	}
	if (kv_cache.step) {
		line += std::format(
			", step {} {}", kv_cache.step->step, kv_cache.step->is_computing() ? "running" : "waiting");
		if (!kv_cache.step->is_computing())
			line += std::format(" at all-reduce {}", kv_cache.step->waiting_allreduce);
	}
	return line;
}

// ---- what a step takes and gives

const StepInputsOutputs &Lane::step_inputs_outputs(int32_t step) const
{
	std::map<int32_t, StepInputsOutputs> &cached_steps = run_->step_cache_;
	if (run_->step_cache_key_.update(
		    { hosted_shard_.current_shard(), hosted_shard_.load_epoch(), hosted_shard_.storage_version() }))
		cached_steps.clear();
	const auto compute = [&] {
		return env_.graph.step_inputs_outputs(request_id_, loaded_request()->steps,
			hosted_shard_.current_shard(), env_.id, hosted_shard_.storage_diff_for_steps(), step);
	};
	if (const auto found = cached_steps.find(step); found != cached_steps.end()) {
		verify_.check([&] { return found->second == compute(); }, [&] {
			return std::format(
				"the cached inputs and outputs of step {} differ from the recomputed ones", step);
		});
		return found->second;
	}
	// Entries far behind this step are dropped, except those of the next steps. A log is backfilled in step order,
	// at most max_backfill_steps at a time (find_log_backfill), so older entries are not needed.
	const int32_t max_backfill_steps = env_.max_providers();
	const int32_t oldest_kept_step = step - max_backfill_steps;
	std::erase_if(cached_steps, [&](const auto &entry) {
		return entry.first < oldest_kept_step && !is_within_fetch_ahead(entry.first);
	});
	return cached_steps.emplace(step, compute()).first->second;
}

// The rows depend on the step's own tokens and on the row_history_tokens tokens before them. A position past the prompt
// has a token that a step made: the first such token comes from the last prompt step.
Lane::RowTokens Lane::find_row_tokens(int tables_stage, int32_t step) const
{
	const std::vector<int32_t> &prompt = loaded_request()->request.prompt;
	const std::map<int32_t, int32_t> &tokens = loaded_request()->tokens;
	const RequestSteps &steps = loaded_request()->steps;
	const int prompt_length = (int)prompt.size();
	const int history_length =
		std::min(env_.graph.stage_shape(tables_stage).row_history_tokens, steps.first_position(step));
	RowTokens rows;
	for (int position = steps.first_position(step) - history_length; position < steps.end_position(step);
		position++) {
		if (position < prompt_length) {
			rows.tokens.push_back(prompt[(size_t)position]);
			continue;
		}
		const int32_t token_step = steps.prompt_step_count() - 1 + (position - prompt_length);
		if (const auto found = tokens.find(token_step); found != tokens.end())
			rows.tokens.push_back(found->second);
		else
			rows.missing_steps.push_back(token_step);
	}
	return rows;
}

// ---- its values

const std::vector<char> *Lane::find_value(const ValueName &name) const
{
	return run_ ? run_->values.find_bytes(name) : nullptr;
}

bool Lane::is_in_memory(const ValueName &name) const
{
	if (is_request_or_token(name))
		return run_ && request_headers_.is_in_memory(name);
	return find_value(name) != nullptr;
}

// A step value is also listed in ChangeList::run_value_puts. The log and the memory share its bytes.
void Lane::store_value(const ValueName &name, std::vector<char> &&bytes)
{
	if (is_request_or_token(name)) {
		request_headers_.store_value(name, std::move(bytes));
		return;
	}
	// Whoever reads a held stage output relies on it being well-formed.
	if (name.kind == ValueKind::stage_output && !decode_stage_output(bytes))
		return;
	run_->values.store(name, std::move(bytes), RunValues::RetainReason::step);
	changes_.run_value_puts.push_back(name);
	if (is_on_shard() && is_logged(env_.layout, hosted_shard_.current_shard(), name))
		logs_.put(own_log_id(), name, run_->values.share_bytes(name), storage_);
}

void Lane::take_own_rows(const ValueName &rows, const std::vector<char> &bytes)
{
	run_->values.store(rows, std::vector<char>(bytes), RunValues::RetainReason::step);
}

void Lane::store_on_demand_value(const ValueName &name, std::vector<char> &&bytes)
{
	run_->values.store(name, std::move(bytes), RunValues::RetainReason::on_demand);
}

void Lane::drop_on_demand_values(const std::vector<ValueName> &names)
{
	if (names.empty())
		return;
	run_->values.drop_if([&](const ValueName &name, const RunValues::HeldValue &value) {
		return value.reason == RunValues::RetainReason::on_demand &&
			std::binary_search(names.begin(), names.end(), name);
	});
}

// Which values can be dropped depends on the key alone, so they are scanned only when the key has changed.
void Lane::drop_unneeded_values(const std::vector<int32_t> &asked_head_steps, uint64_t on_demand_version)
{
	RunValues &values = run_->values;
	const auto key = [&] {
		return RequestRun::RetainKey{ hosted_shard_.current_shard(), run_->kv_cache.last_step, values.version(),
			on_demand_version };
	};
	const auto can_drop = [&](const ValueName &name, const RunValues::HeldValue &value) {
		return can_leave_memory(asked_head_steps, name, value);
	};
	if (run_->retain_key.matches(key())) {
		const auto none_can_drop = [&] {
			return std::none_of(values.all().begin(), values.all().end(),
				[&](const auto &entry) { return can_drop(entry.first, entry.second); });
		};
		verify_.check(none_can_drop,
			"the run holds a step value it could drop, though nothing changed since it last looked");
		return;
	}
	values.drop_if(can_drop);
	// The key is taken after the drop, because the drop changes RunValues::version.
	run_->retain_key.set(key());
}

bool Lane::can_leave_memory(
	const std::vector<int32_t> &asked_head_steps, const ValueName &name, const RunValues::HeldValue &value) const
{
	if (value.reason != RunValues::RetainReason::step)
		return false;
	// The input of a partial sum for the head stays until that partial sum is made for the node that asked.
	const bool is_head_asked =
		std::find(asked_head_steps.begin(), asked_head_steps.end(), name.step) != asked_head_steps.end();
	if (env_.graph.is_head_input(name) && is_head_asked)
		return false;
	const auto is_held = [&](const ValueName &other) { return find_value(other) != nullptr; };
	return !env_.graph.belongs_in_memory(name, hosted_shard_.current_shard(), run_->kv_cache.last_step, is_held);
}

// ---- its stage's log

LogProgress Lane::log_progress() const
{
	const RequestHeaders::LoadedRequest *request = loaded_request();
	if (!is_on_shard() || !request)
		return {};
	Log *log = logs_.find(own_log_id());
	if (!log)
		return {};
	const int32_t shard = hosted_shard_.current_shard();
	// Whether a step logs its table rows depends on whether the storage holds the tables now (storage_diff), not on
	// whether it did when the weights were loaded (storage_diff_for_steps). Once the tables are stored, the rows
	// are read from them and are not logged.
	const auto names = [&](int32_t step) -> LoggedNamesByStep::Names {
		if (step >= request->steps.step_count())
			return std::nullopt;
		const StepInputsOutputs inputs_outputs = env_.graph.step_inputs_outputs(
			request_id_, request->steps, shard, env_.id, hosted_shard_.storage_diff(), step);
		return logged_values(env_.layout, shard, inputs_outputs);
	};
	return log->update_progress(shard,
		LoggedNamesByStep{ { .shard = shard, .storage_version = hosted_shard_.storage_version() }, names },
		verify_);
}

// ---- memory budget

RunValuesBudget step_values_budget(const Layout &layout, int tokens, const BytesPerToken &bytes_per_token)
{
	const uint64_t chunk_tokens = (uint64_t)std::max(tokens, 1),
		       allreduces = (uint64_t)std::max(bytes_per_token.allreduces, 0);
	const uint64_t handoff = layout.G > 1 && layout.P > 1 ? bytes_per_token.handoff : 0;
	RunValuesBudget budget;
	budget.whole_per_layer = chunk_tokens * bytes_per_token.sums + allreduces * value_overhead_bytes;
	budget.whole_ple = chunk_tokens * bytes_per_token.ple_sum + value_overhead_bytes;
	const uint64_t input_and_output = 2 * bytes_per_token.stage_output;
	// the sum of the previous stage's handoff, and this shard's partial sum of its own stage's
	const uint64_t handoffs = 2 * handoff;
	constexpr uint64_t token_bytes = sizeof(int32_t);
	constexpr uint64_t rest_values = 6;  // these two and two, the table rows and the token
	budget.whole_rest = chunk_tokens * (input_and_output + handoffs + bytes_per_token.table_rows) + token_bytes +
		rest_values * value_overhead_bytes;
	return budget;
}

RunValuesBudget max_run_values(
	const Layout &layout, const GroupConfig &group_config, int tokens, const BytesPerToken &bytes_per_token)
{
	// each of at most `tokens` tokens
	const uint64_t steps = (uint64_t)max_steps_in_memory(group_config.link);
	const uint64_t chunk_tokens = (uint64_t)std::max(tokens, 1), P = (uint64_t)layout.P,
		       allreduces = (uint64_t)std::max(bytes_per_token.allreduces, 0);
	const uint64_t handoff = layout.G > 1 && P > 1 ? bytes_per_token.handoff : 0;
	RunValuesBudget budget = step_values_budget(layout, tokens, bytes_per_token);
	for (uint64_t *whole : { &budget.whole_per_layer, &budget.whole_ple, &budget.whole_rest })
		*whole *= steps;
	// In flight, for the current step: this shard's own partial sum of each all-reduce, no larger than the sum. It
	// is kept until the KV cache has passed the step.
	budget.current_step_per_layer = chunk_tokens * bytes_per_token.sums + allreduces * value_overhead_bytes;
	budget.current_step_ple = chunk_tokens * bytes_per_token.ple_sum + value_overhead_bytes;
	// For the all-reduce under way: the other shards' partial sums (for the handoff, all P of the previous stage);
	// in slices, this rank's slice of each and the other slices of the sum; at the head, the argmaxes. And for each
	// value that is arriving, at most one parity piece that is kept (PieceAssembly::kept_parity).
	const uint64_t bytes_per_arrival = value_overhead_bytes + piece_bytes;
	if (P > 1) {
		const uint64_t partial_sums =
			std::max((P - 1) * chunk_tokens * bytes_per_token.max_partial_sum, P * chunk_tokens * handoff);
		// This rank's slices of the partial sums are together as large as one of them, and so is the sum.
		const uint64_t slices = 2 * chunk_tokens * bytes_per_token.max_partial_sum;
		// from each shard: its partial sum, a slice of it, and a slice of the sum
		const uint64_t allreduce_arrivals = 3 * P;
		budget.current_step_rest += partial_sums + slices + allreduce_arrivals * bytes_per_arrival;
	}
	// At most one of every shard among those this shard gathers, and one among the partial sums of its stage.
	const uint64_t argmaxes = 2 * (uint64_t)layout.S;
	constexpr uint64_t input_and_table_rows = 2;
	budget.current_step_rest += argmaxes * local_argmax_bytes + input_and_table_rows * bytes_per_arrival;
	return budget;
}

}  // namespace protocol
