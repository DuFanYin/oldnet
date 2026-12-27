#include "protocol/serving/on_demand_values.h"

#include <algorithm>

#include "protocol/base/formats.h"

namespace protocol {

// ---- which values the run makes, and from what

bool OnDemandValues::can_produce(const ValueName &name) const
{
	const RequestHeaders::LoadedRequest *request = lane_.loaded_request();
	if (!request || name.step >= request->steps.step_count() || !lane_.env().graph.is_on_demand(name))
		return false;
	return name.kind == ValueKind::table_rows ? hosted_shard_.stored_tables().count(name.stage_or_shard) > 0
						  : name.stage_or_shard == hosted_shard_.current_shard();
}

OnDemandValues::Source OnDemandValues::source_of(const ValueName &name) const
{
	if (!can_produce(name))
		return Source::none;
	const bool is_only_read = name.kind == ValueKind::table_rows && inputs_of(name).empty();
	return is_only_read ? Source::from_storage : Source::from_inputs;
}

std::vector<ValueName> OnDemandValues::inputs_of(const ValueName &name) const
{
	const RequestId &request = lane_.request();
	std::vector<ValueName> names;
	if (name.kind == ValueKind::partial_sum) {
		names.push_back(stage_output_name(request, lane_.env().graph.last_stage(), name.step));
	} else if (name.kind == ValueKind::table_rows) {
		const Lane::RowTokens rows = lane_.find_row_tokens(name.stage_or_shard, name.step);
		for (int32_t step : rows.missing_steps)
			names.push_back(token_name(request, step));
	}
	return names;
}

std::vector<int32_t> OnDemandValues::asked_head_steps() const
{
	std::vector<int32_t> steps;
	for (const auto &[name, job] : jobs_)
		if (name.kind == ValueKind::partial_sum)
			steps.push_back(name.step);
	return steps;
}

// ---- jobs

void OnDemandValues::record_ask(const ValueName &name, int32_t asker, uint64_t now)
{
	if (lane_.find_value(name)) {
		if (const auto value = produced_.find(name); value != produced_.end())
			value->second = now;
		return;
	}
	if (const auto found = jobs_.find(name); found != jobs_.end()) {
		OnDemandJob &job = found->second;
		if (job.last_asker != asker)
			version_++;
		job.last_asker = asker;
		job.last_asked_at = now;
		return;
	}
	if (!can_produce(name))
		return;
	jobs_[name] = OnDemandJob{ .last_asked_at = now, .last_asker = asker };
	version_++;
	asked_since_.add(now);
}

bool OnDemandValues::start_own_rows_job(const ValueName &rows, uint64_t now)
{
	if (!can_produce(rows) || has_job(rows))
		return false;
	record_ask(rows, lane_.env().id, now);
	return true;
}

void OnDemandValues::start_ready_jobs()
{
	for (auto it = jobs_.begin(); it != jobs_.end();) {
		const ValueName &name = it->first;
		OnDemandJob &job = it->second;
		if (!job.is_reading && !can_produce(name)) {
			it = jobs_.erase(it);
			version_++;
			continue;
		}
		if (!job.is_reading && name.kind == ValueKind::partial_sum)
			start_head(name);
		else if (!job.is_reading)
			start_row_read(name, job);
		++it;
	}
}

// The compute side makes one at a time. It needs the shard's weights and the last stage's output of the step.
void OnDemandValues::start_head(const ValueName &partial_sum)
{
	const bool is_busy =
		head_in_progress_.step != no_step && head_in_progress_.load_epoch == hosted_shard_.load_epoch();
	if (is_busy || !hosted_shard_.is_loaded())
		return;
	const std::vector<char> *output =
		lane_.find_value(stage_output_name(lane_.request(), lane_.env().graph.last_stage(), partial_sum.step));
	if (!output)
		return;
	// Lane::store_value keeps only well-formed outputs.
	const StageOutput input = *decode_stage_output(*output);
	compute_.compute_head(lane_.run()->id, partial_sum.step,
		std::vector<char>(input.hidden_state.begin(), input.hidden_state.end()));
	head_in_progress_ = OnDemandHead{ .load_epoch = hosted_shard_.load_epoch(), .step = partial_sum.step };
}

// Needs every token that the rows are made from.
void OnDemandValues::start_row_read(const ValueName &rows, OnDemandJob &job)
{
	Lane::RowTokens row_tokens = lane_.find_row_tokens(rows.stage_or_shard, rows.step);
	if (!row_tokens.missing_steps.empty())
		return;
	const int token_count = lane_.loaded_request()->steps.token_count(rows.step);
	storage_.read_table_rows(
		lane_.run()->id.number, rows.stage_or_shard, rows.step, token_count, std::move(row_tokens.tokens));
	job.is_reading = true;
	version_++;
}

ValueName OnDemandValues::finish_head(int32_t step, uint64_t now)
{
	if (head_in_progress_.step == step)
		head_in_progress_ = OnDemandHead{};
	const ValueName partial_sum =
		partial_sum_name(lane_.request(), hosted_shard_.loaded_shard(), head_allreduce, step);
	finish_job(partial_sum, now);
	return partial_sum;
}

void OnDemandValues::finish_job(const ValueName &name, uint64_t now)
{
	if (jobs_.erase(name))
		version_++;
	produced_[name] = now;
	produced_since_.add(now);
}

// ---- what no node has asked for within the timeout

std::vector<ValueName> OnDemandValues::take_expired(uint64_t now, uint64_t timeout, const Verifier &verify)
{
	drop_expired_jobs(now, timeout, verify);
	return take_expired_values(now, timeout, verify);
}

void OnDemandValues::drop_expired_jobs(uint64_t now, uint64_t timeout, const Verifier &verify)
{
	const auto is_expired = [&](const auto &entry) {
		const OnDemandJob &job = entry.second;
		return !job.is_reading && now - job.last_asked_at > timeout;
	};
	const auto none_is_expired = [&] { return std::none_of(jobs_.begin(), jobs_.end(), is_expired); };
	const char *mismatch = "an on-demand job has expired, though the earliest ask says none has";
	if (!asked_since_.may_have_expired(now, timeout, verify, none_is_expired, mismatch))
		return;
	if (std::erase_if(jobs_, is_expired))
		version_++;
	uint64_t earliest = no_time;
	for (const auto &[name, job] : jobs_)
		if (!job.is_reading)
			earliest = std::min(earliest, job.last_asked_at);
	asked_since_.reset_to(earliest);
}

std::vector<ValueName> OnDemandValues::take_expired_values(uint64_t now, uint64_t timeout, const Verifier &verify)
{
	const auto is_expired = [&](const auto &entry) { return now - entry.second > timeout; };
	const auto none_is_expired = [&] { return std::none_of(produced_.begin(), produced_.end(), is_expired); };
	const char *mismatch = "a value made on demand has expired, though the earliest ask says none has";
	std::vector<ValueName> expired;
	if (!produced_since_.may_have_expired(now, timeout, verify, none_is_expired, mismatch))
		return expired;
	uint64_t earliest = no_time;
	for (const auto &entry : produced_) {
		if (is_expired(entry))
			expired.push_back(entry.first);
		else
			earliest = std::min(earliest, entry.second);
	}
	std::erase_if(produced_, is_expired);
	produced_since_.reset_to(earliest);
	return expired;
}

}  // namespace protocol
