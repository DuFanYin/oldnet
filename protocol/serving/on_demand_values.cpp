#include "protocol/serving/on_demand_values.h"

#include <algorithm>

#include "protocol/base/formats.h"
#include "protocol/base/reduce.h"

namespace protocol {

// ---- what the run does on demand, and from what

bool OnDemandValues::can_produce(const ValueName &name) const
{
	const RequestHeaders::LoadedRequest *request = lane_.loaded_request();
	return request && name.request == lane_.request() && name.step < request->steps.step_count() &&
		lane_.env().graph.is_on_demand(name) && name.shard() == hosted_shard_.current_shard();
}

bool OnDemandValues::stores_tables_of(const ValueName &rows) const
{
	const RequestHeaders::LoadedRequest *request = lane_.loaded_request();
	return request && rows.request == lane_.request() && rows.step < request->steps.step_count() &&
		hosted_shard_.stored_tables().contains(rows.stage());
}

bool OnDemandValues::can_read_rows(const ValueName &name) const
{
	return name.kind == ValueKind::table_rows && stores_tables_of(name) && inputs_of(name).empty();
}

bool OnDemandValues::is_missing_row_tokens(const ValueName &name) const
{
	return name.kind == ValueKind::table_rows && stores_tables_of(name) && !inputs_of(name).empty();
}

std::vector<ValueName> OnDemandValues::inputs_of(const ValueName &name) const
{
	const RequestId &request = lane_.request();
	std::vector<ValueName> names;
	if (name.kind == ValueKind::partial_sum) {
		names.push_back(stage_output_name(request, lane_.env().graph.last_stage(), name.step));
	} else if (name.kind == ValueKind::table_rows) {
		const Lane::RowTokens rows = lane_.find_row_tokens(name.stage(), name.step);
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
	if (!can_produce(name) && !is_missing_row_tokens(name))
		return;
	jobs_[name] = OnDemandJob{ .last_asked_at = now, .last_asker = asker };
	version_++;
	asked_since_.add(now);
}

void OnDemandValues::start_ready_jobs()
{
	const auto cannot_be_produced = [&](const auto &entry) {
		return entry.first.kind == ValueKind::partial_sum && !can_produce(entry.first);
	};
	if (std::erase_if(jobs_, cannot_be_produced))
		version_++;
	for (const auto &[name, job] : jobs_)
		if (name.kind == ValueKind::partial_sum)
			start_head(name);
}

bool OnDemandValues::start_rows_read(const ValueName &rows, NodeStorage &storage) const
{
	if (!can_read_rows(rows))
		return false;
	Lane::RowTokens row_tokens = lane_.find_row_tokens(rows.stage(), rows.step);
	storage.read_table_rows(
		rows, lane_.loaded_request()->steps.token_count(rows.step), std::move(row_tokens.tokens));
	return true;
}

std::vector<ValueName> OnDemandValues::take_readable_rows()
{
	std::vector<ValueName> readable;
	for (const auto &[name, job] : jobs_)
		if (can_read_rows(name))
			readable.push_back(name);
	for (const ValueName &rows : readable)
		jobs_.erase(rows);
	if (!readable.empty())
		version_++;
	return readable;
}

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
	// Lane::put_value keeps only well-formed outputs.
	const StageOutput input = *decode_stage_output(*output);
	compute_.compute_head(lane_.run()->id, partial_sum.step,
		std::vector<char>(input.hidden_state.begin(), input.hidden_state.end()));
	head_in_progress_ = OnDemandHead{ .load_epoch = hosted_shard_.load_epoch(), .step = partial_sum.step };
}

ValueName OnDemandValues::finish_head(int32_t step, uint64_t now)
{
	if (head_in_progress_.step == step)
		head_in_progress_ = OnDemandHead{};
	const ValueName partial_sum =
		partial_sum_name(lane_.request(), hosted_shard_.loaded_shard(), head_allreduce, step);
	if (jobs_.erase(partial_sum))
		version_++;
	produced_[partial_sum] = now;
	produced_since_.add(now);
	return partial_sum;
}

// ---- what no node has asked for within the timeout

std::vector<ValueName> OnDemandValues::take_expired(uint64_t now, uint64_t timeout, const Verifier &verify)
{
	drop_expired_jobs(now, timeout, verify);
	return take_expired_values(now, timeout, verify);
}

void OnDemandValues::drop_expired_jobs(uint64_t now, uint64_t timeout, const Verifier &verify)
{
	const auto is_expired = [&](const auto &entry) { return now - entry.second.last_asked_at > timeout; };
	const auto none_is_expired = [&] { return std::none_of(jobs_.begin(), jobs_.end(), is_expired); };
	const char *mismatch = "an on-demand job has expired, though the earliest ask says none has";
	if (!asked_since_.may_have_expired(now, timeout, verify, none_is_expired, mismatch))
		return;
	if (std::erase_if(jobs_, is_expired))
		version_++;
	uint64_t earliest = no_time;
	for (const auto &[name, job] : jobs_)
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

uint64_t OnDemandValues::max_memory_bytes(const Layout &layout)
{
	const uint64_t steps = (uint64_t)layout.P * fetch_ahead_steps;
	const uint64_t head_partial_sums = steps * (local_argmax_bytes + value_overhead_bytes);
	const uint64_t row_jobs = (uint64_t)layout.table_stages.size() * steps * value_overhead_bytes;
	return head_partial_sums + row_jobs;
}

}  // namespace protocol
