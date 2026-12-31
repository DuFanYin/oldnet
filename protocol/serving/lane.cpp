// The lane's run, its values, its log's progress and its memory budget. lane_steps.cpp has the steps and the compute
// side's answers; lane_replay.cpp has replay and backfill.
#include "protocol/serving/lane.h"

#include <algorithm>
#include <format>

#include "common/expect.h"
#include "protocol/base/allreduce_load.h"
#include "protocol/base/formats.h"
#include "protocol/base/reduce.h"

namespace protocol {

Lane::Lane(const Env &env, const Verifier &verify, const HostedShard &hosted_shard, ComputeSide &compute,
	NodeStorage &storage, Logs &logs, RequestHeaders &headers, const StoredObjects &stored_objects,
	ChangeList &changes)
	: env_(env),
	  verify_(verify),
	  hosted_shard_(hosted_shard),
	  compute_(compute),
	  storage_(storage),
	  logs_(logs),
	  request_headers_(headers),
	  stored_objects_(stored_objects),
	  changes_(changes)
{
}

RequestRun::RequestRun(const RunId &id, uint32_t kv_cache_version, const Env &env, const Verifier &verify,
	const HostedShard &hosted_shard, ComputeSide &compute, NodeStorage &storage, Logs &logs,
	RequestHeaders &headers, const StoredObjects &stored_objects, ChangeList &changes,
	uint64_t &storage_blocked_count)
	: env_(env),
	  verify_(verify),
	  hosted_shard_(hosted_shard),
	  compute_(compute),
	  storage_(storage),
	  logs_(logs),
	  request_headers_(headers),
	  stored_objects_(stored_objects),
	  changes_(changes),
	  storage_blocked_count_(storage_blocked_count),
	  id_(id),
	  values_(changes.held_changed),
	  kv_cache_(kv_cache_version)
{
}

// ---- the request and its run

bool Lane::switch_request(const std::optional<RequestId> &request)
{
	const RequestId next = request.value_or(RequestId{});
	if (next == request_id_)
		return false;
	if (run_) {
		compute_.end_run(run_->id().number);
		run_.reset();
	}
	record_ = LaneRecord{};
	request_id_ = next;
	if (request)
		run_.emplace(RunId{ ++run_counter_, request_id_ }, ++version_counter_, env_, verify_, hosted_shard_,
			compute_, storage_, logs_, request_headers_, stored_objects_, changes_, storage_blocked_count_);
	request_headers_.load_request(request);
	changes_.clear_run();
	return true;
}

bool RequestRun::advance()
{
	if (kv_cache_.last_step == no_step) {
		// A new KV cache has other values in memory than the one before. What waits to be written of other logs
		// must have made room for them, as for a step (start_step).
		if (waits_for_storage(count_unwritten_steps_of_other_logs() >= max_unwritten_steps))
			return false;
		start_empty_kv_cache();
		return true;
	}
	if (kv_cache_.installing_step())
		return false;
	// spec/decisions/log-replay: InstallSnapshot
	if (install_snapshot())
		return true;
	// spec/decisions/log-replay: Replay
	if (start_log_reads())
		return true;
	if (resume_step())
		return true;
	// spec/decisions/log-replay: TakeInput
	return start_step();
}

void Lane::drop_kv_cache()
{
	if (!run_)
		return;
	compute_.drop_kv_cache(run_->id().number);
	run_->kv_cache_ = KvCacheState{ .version = ++version_counter_ };
}

void RequestRun::record_idle_since(Time now)
{
	if (kv_cache_.step() && kv_cache_.step()->is_computing())
		kv_cache_.idle_since.reset();
	else if (!kv_cache_.idle_since)  // a KV cache just made counts like one whose computing has just stopped
		kv_cache_.idle_since = now;
}

bool RequestRun::is_within_fetch_ahead(int32_t step) const
{
	const int32_t last = kv_cache_.last_step;
	return last != no_step && step > last && step <= last + fetch_ahead_steps;
}

// ---- what the node tells others of the lane

LaneRecord RequestRun::make_record() const
{
	LaneRecord lane_record;
	// 0 also if the request itself is not here: has_request tells the two apart
	lane_record.first_missing_token_step = request_headers_.first_missing_token_step(id_.request).value_or(0);
	lane_record.has_request = request_headers_.is_in_storage(request_name(id_.request));
	lane_record.kv_cache_step = kv_cache_.last_step;
	lane_record.log_progress = log_progress();
	if (kv_cache_.step())
		lane_record.computing_step = kv_cache_.step()->step;
	return lane_record;
}

std::string RequestRun::describe_waiting() const
{
	std::string line = std::format("; request {}: cache {}", id_.request.str(), kv_cache_.last_step);
	const RequestHeaders::LoadedRequest *request = loaded_request();
	if (request && !request->tokens.empty()) {
		const auto &tokens = request->tokens;
		const int32_t first = tokens.begin()->first, last = tokens.rbegin()->first;
		line += std::format(", tokens of steps {} to {} ({})", first, last, tokens.size());
	}
	if (kv_cache_.step()) {
		line += std::format(", step {} {}", kv_cache_.step()->step,
			kv_cache_.step()->is_computing() ? "running" : "waiting");
		if (!kv_cache_.step()->is_computing())
			line += std::format(" at all-reduce {}", *kv_cache_.step()->waiting_allreduce());
	}
	return line;
}

// ---- what a step takes and gives

const StepInputsOutputs &RequestRun::step_inputs_outputs(int32_t step) const
{
	common::expect(loaded_request() != nullptr);
	if (step_cache_key_.update(
		    { hosted_shard_.current_shard(), hosted_shard_.load_epoch(), hosted_shard_.storage_version() }))
		step_cache_.clear();
	const auto compute = [&] {
		return env_.graph.step_inputs_outputs(id_.request, loaded_request()->steps,
			hosted_shard_.current_shard(), env_.id, hosted_shard_.storage_diff_for_steps(), step);
	};
	if (const auto found = step_cache_.find(step); found != step_cache_.end()) {
		verify_.check([&] { return found->second == compute(); }, [&] {
			return std::format(
				"the cached inputs and outputs of step {} differ from the recomputed ones", step);
		});
		return found->second;
	}
	// A log is backfilled in step order, at most max_backfill_steps at a time (find_log_backfill), so entries
	// further back are not needed again.
	const int32_t max_backfill_steps = env_.max_providers();
	const int32_t oldest_kept_step = step - max_backfill_steps;
	std::erase_if(step_cache_, [&](const auto &entry) {
		return entry.first < oldest_kept_step && !is_within_fetch_ahead(entry.first);
	});
	return step_cache_.emplace(step, compute()).first->second;
}

RequestRun::RowTokens RequestRun::find_row_tokens(int32_t tables_stage, int32_t step) const
{
	common::expect(loaded_request() != nullptr);
	const std::vector<int32_t> &prompt = loaded_request()->request.prompt;
	const std::map<int32_t, int32_t> &tokens = loaded_request()->tokens;
	const RequestSteps &steps = loaded_request()->steps;
	const int prompt_length = common::narrow<int>(prompt.size());
	const int history_length =
		std::min(env_.graph.stage_shape(tables_stage).row_history_tokens, steps.first_position(step));
	RowTokens rows;
	for (int position = steps.first_position(step) - history_length; position < steps.end_position(step);
		position++) {
		if (position < prompt_length) {
			rows.tokens.push_back(prompt[static_cast<size_t>(position)]);
			continue;
		}
		// the first token after the prompt comes from the last prompt step
		const int32_t token_step = steps.prompt_step_count() - 1 + (position - prompt_length);
		if (const auto found = tokens.find(token_step); found != tokens.end())
			rows.tokens.push_back(found->second);
		else
			rows.missing_steps.push_back(token_step);
	}
	return rows;
}

// ---- its values

bool Lane::is_in_memory(const ValueName &name) const
{
	if (!run_)
		return false;
	return is_request_or_token(name) ? request_headers_.is_in_memory(name) : run_->find_value(name) != nullptr;
}

void RequestRun::put_value(const ValueName &name, std::vector<char> &&bytes)
{
	if (is_request_or_token(name)) {
		request_headers_.put_value(name, std::move(bytes));
		return;
	}
	if (name.kind == ValueKind::stage_output && !decode_stage_output(bytes))
		return;
	values_.put(name, std::move(bytes), RunValues::RetainReason::step);
	changes_.run_value_puts.push_back(name);
	if (is_on_shard() && is_logged(env_.layout, hosted_shard_.current_shard(), name))
		logs_.put(own_log_id(), name, values_.share_bytes(name), storage_,
			is_within_fetch_ahead(name.step) ? LoggedFor::step : LoggedFor::backfill);
}

void RequestRun::take_own_rows(const ValueName &rows, const std::vector<char> &bytes)
{
	values_.put(rows, std::vector<char>(bytes), RunValues::RetainReason::step);
}

void RequestRun::put_on_demand_value(const ValueName &name, std::vector<char> &&bytes)
{
	values_.put(name, std::move(bytes), RunValues::RetainReason::on_demand);
}

void RequestRun::drop_on_demand_values(const std::vector<ValueName> &names)
{
	if (names.empty())
		return;
	values_.drop_if([&](const ValueName &name, const RunValues::HeldValue &value) {
		return value.reason == RunValues::RetainReason::on_demand &&
			std::binary_search(names.begin(), names.end(), name);
	});
}

void RequestRun::drop_unneeded_values(const std::vector<int32_t> &asked_head_steps, uint64_t on_demand_version)
{
	const auto key = [&] {
		return RetainKey{ hosted_shard_.current_shard(), kv_cache_.last_step, values_.version(),
			on_demand_version };
	};
	const auto can_drop = [&](const ValueName &name, const RunValues::HeldValue &value) {
		return can_drop_step_value(asked_head_steps, name, value);
	};
	if (retain_key_.matches(key())) {
		verify_.check([&] {
			return std::none_of(values_.all().begin(), values_.all().end(),
				[&](const auto &entry) { return can_drop(entry.first, entry.second); });
		}, "the run holds a step value it could drop, though nothing changed since it last looked");
		return;
	}
	values_.drop_if(can_drop);
	// The key is taken after the drop, because the drop changes RunValues::version.
	retain_key_.set(key());
}

bool RequestRun::can_drop_step_value(
	const std::vector<int32_t> &asked_head_steps, const ValueName &name, const RunValues::HeldValue &value) const
{
	if (value.reason != RunValues::RetainReason::step)
		return false;
	const bool is_head_asked =
		std::find(asked_head_steps.begin(), asked_head_steps.end(), name.step) != asked_head_steps.end();
	if (env_.graph.is_head_input(name) && is_head_asked)
		return false;
	const auto is_held = [&](const ValueName &other) { return find_value(other) != nullptr; };
	return !env_.graph.belongs_in_memory(name, hosted_shard_.current_shard(), kv_cache_.last_step, is_held);
}

// ---- its stage's log

LogProgress RequestRun::log_progress() const
{
	const RequestHeaders::LoadedRequest *request = loaded_request();
	if (!is_on_shard() || !request)
		return {};
	const int32_t shard = hosted_shard_.current_shard();
	// storage_diff, not storage_diff_for_steps: once the storage holds the tables, a step's rows are read from them
	// and not logged, even if the compute side was loaded without them.
	const auto names = [&](int32_t step) -> LoggedNamesByStep::Names {
		if (step >= request->steps.step_count())
			return std::nullopt;
		const StepInputsOutputs inputs_outputs = env_.graph.step_inputs_outputs(
			id_.request, request->steps, shard, env_.id, hosted_shard_.storage_diff(), step);
		return logged_values(env_.layout, shard, inputs_outputs);
	};
	return logs_.update_progress(own_log_id(), shard,
		LoggedNamesByStep{ { .shard = shard, .storage_version = hosted_shard_.storage_version() }, names },
		verify_);
}

// ---- memory budget

RunValuesBudget step_values_budget(const Layout &layout, int tokens, const BytesPerToken &bytes_per_token)
{
	const uint64_t chunk_tokens = static_cast<uint64_t>(std::max(tokens, 1)),
		       allreduces = static_cast<uint64_t>(std::max(bytes_per_token.allreduces, 0));
	const uint64_t handoff = layout.G > 1 && layout.P > 1 ? bytes_per_token.handoff : 0;
	RunValuesBudget budget;
	budget.whole_per_layer = chunk_tokens * bytes_per_token.sums + allreduces * value_overhead_bytes;
	budget.whole_ple = chunk_tokens * bytes_per_token.ple_sum + value_overhead_bytes;
	const uint64_t input_and_output = 2 * bytes_per_token.stage_output;
	// the sum of the previous stage's handoff, and this shard's partial sum of its own stage's
	const uint64_t handoffs = 2 * handoff;
	constexpr uint64_t token_bytes = sizeof(int32_t);
	constexpr uint64_t rest_values = 6;  // input, output, the two of the handoffs, table rows, token
	budget.whole_rest = chunk_tokens * (input_and_output + handoffs + bytes_per_token.table_rows) + token_bytes +
		rest_values * value_overhead_bytes;
	return budget;
}

RunValuesBudget max_run_values(
	const Layout &layout, const GroupConfig &group_config, int tokens, const BytesPerToken &bytes_per_token)
{
	const uint64_t steps = static_cast<uint64_t>(max_steps_in_memory(group_config.link));
	const uint64_t chunk_tokens = static_cast<uint64_t>(std::max(tokens, 1)), P = static_cast<uint64_t>(layout.P);
	const uint64_t handoff = layout.G > 1 && P > 1 ? bytes_per_token.handoff : 0;
	const RunValuesBudget step = step_values_budget(layout, tokens, bytes_per_token);
	// For the current step: this shard's own partial sum of each all-reduce, no larger than the sum. It is kept
	// until the KV cache has passed the step.
	RunValuesBudget budget{ .whole_per_layer = steps * step.whole_per_layer,
		.whole_ple = steps * step.whole_ple,
		.whole_rest = steps * step.whole_rest,
		.current_step_per_layer = step.whole_per_layer,
		.current_step_ple = step.whole_ple };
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
	const uint64_t argmaxes = 2 * static_cast<uint64_t>(layout.S);
	constexpr uint64_t input_and_table_rows = 2;
	budget.current_step_rest += argmaxes * local_argmax_bytes + input_and_table_rows * bytes_per_arrival;
	return budget;
}

}  // namespace protocol
