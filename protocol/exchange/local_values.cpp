#include "protocol/exchange/local_values.h"

#include <algorithm>
#include <memory>
#include <utility>

namespace protocol {

// By priority: the longest value read. Of the logs, what steps ask for is of one step; the rest has room for a range.
static ByPriority<uint64_t> max_value_bytes(uint64_t range_bytes, uint64_t max_step_value_bytes)
{
	return { { max_step_value_bytes, max_step_value_bytes, range_bytes, range_bytes } };
}

LocalValues::LocalValues(const Env &env, const NodeRecord &node_record, const Lane &lane, RequestHeaders &headers,
	Logs &logs, const HostedShard &hosted_shard, const StoredObjects &stored_objects, NodeStorage &storage,
	uint64_t max_step_value_bytes, ChangeList &changes)
	: env_(env),
	  node_record_(node_record),
	  lane_(lane),
	  request_headers_(headers),
	  logs_(logs),
	  hosted_shard_(hosted_shard),
	  stored_objects_(stored_objects),
	  storage_(storage),
	  range_reads_(max_value_bytes(env.config.range_bytes, env.config.range_bytes), changes.ranges_read_for_peers),
	  log_reads_(max_value_bytes(env.config.range_bytes, max_step_value_bytes), changes.logs_read_for_peers)
{
}

// ---- which local place takes an arriving value

bool can_use(LocalPlace local_place, const ValueName &name, const Lane &lane, const RequestHeaders &headers)
{
	switch (local_place) {
	case LocalPlace::stored_objects:
		return is_range(name) || name.kind == ValueKind::stage_output || name.kind == ValueKind::sum ||
			(name.kind == ValueKind::partial_sum && name.allreduce_number == handoff_allreduce);
	case LocalPlace::logs:
		return is_request_or_token(name) && !headers.is_in_storage(name);
	case LocalPlace::run: {
		const bool is_lane_request = name.request && lane.run() && lane.request() == name.request;
		return is_lane_request && !lane.run()->find_value(name) && !headers.is_in_storage(name);
	}
	}
	return false;
}

// ---- where a value is

std::optional<LocalPlace> LocalValues::find_local_place(const ValueName &name) const
{
	if (is_range(name))
		return LocalPlace::stored_objects;
	if (!name.request)
		return std::nullopt;
	const bool is_lane_request = lane_.run() && lane_.request() == name.request;
	if (is_lane_request && (find_run_bytes(name) || is_in_storage(LocalPlace::run, name)))
		return LocalPlace::run;
	const bool is_in_logs = log_reads_.has_bytes(whole_name(name)) || is_in_storage(LocalPlace::logs, name);
	if (is_in_logs)
		return LocalPlace::logs;
	return is_lane_request ? std::optional(LocalPlace::run) : std::nullopt;
}

SharedBytes LocalValues::find_bytes(LocalPlace local_place, const ValueName &name, Priority priority) const
{
	switch (local_place) {
	case LocalPlace::stored_objects:
		return range_reads_.find_bytes(name, priority);
	case LocalPlace::logs:
		return find_log_bytes(name, priority);
	case LocalPlace::run:
		if (const SharedBytes bytes = find_run_bytes(name))
			return bytes;
		return name.kind == ValueKind::table_rows ? log_reads_.find_bytes(name, priority) : nullptr;
	}
	return nullptr;
}

SharedBytes LocalValues::find_run_bytes(const ValueName &name) const
{
	if (!lane_.run())
		return nullptr;
	if (SharedBytes bytes = request_headers_.find_value(name))
		return bytes;
	if (SharedBytes bytes = lane_.run()->values().share_bytes(name))
		return bytes;
	if (std::optional<std::vector<char>> slice = lane_.run()->find_slice(name))
		return share(std::move(*slice));
	return nullptr;
}

// The slice shares the whole value, so ReadsForPeers holds that until the last piece of the slice has left.
SharedBytes LocalValues::find_log_bytes(const ValueName &name, Priority priority) const
{
	SharedBytes whole = log_reads_.find_bytes(whole_name(name), priority);
	if (!whole || !name.is_slice())
		return whole;
	std::optional<std::vector<char>> slice = env_.graph.cut_slice(name, *whole);
	if (!slice)
		return nullptr;
	struct CutSlice {
		SharedBytes whole;
		std::vector<char> bytes;
	};
	const auto cut = std::make_shared<const CutSlice>(CutSlice{ .whole = whole, .bytes = std::move(*slice) });
	return SharedBytes(cut, &cut->bytes);
}

bool LocalValues::is_in_storage(LocalPlace local_place, const ValueName &name) const
{
	switch (local_place) {
	case LocalPlace::stored_objects:
		return is_range(name) && stored_objects_.holds(name);
	case LocalPlace::logs:
		return logs_.find_log_with(whole_name(name)) != nullptr || request_headers_.is_in_storage(name);
	case LocalPlace::run:
		return on_demand_values_ && on_demand_values_->can_read_rows(name);
	}
	return false;
}

bool LocalValues::can_produce_on_demand(LocalPlace local_place, const ValueName &name) const
{
	return local_place == LocalPlace::run && on_demand_values_ && on_demand_values_->can_produce(name) &&
		hosted_shard_.loaded_shard() == hosted_shard_.current_shard();
}

bool LocalValues::can_give(const ValueName &name, Priority priority) const
{
	const std::optional<LocalPlace> local_place = find_local_place(name);
	return local_place &&
		(find_bytes(*local_place, name, priority) || is_in_storage(*local_place, name) ||
			can_produce_on_demand(*local_place, name));
}

bool LocalValues::will_hold(LocalPlace local_place, const ValueName &name) const
{
	if (is_in_storage(local_place, name))
		return true;
	return local_place == LocalPlace::run && on_demand_values_ &&
		(on_demand_values_->can_produce(name) || on_demand_values_->is_missing_row_tokens(name) ||
			env_.graph.will_produce(env_.id, node_record_, lane_.record(), name));
}

bool LocalValues::is_read_held_up(LocalPlace local_place, const ValueName &name, Priority priority) const
{
	const ReadsForPeers &reads = local_place == LocalPlace::stored_objects ? range_reads_ : log_reads_;
	const bool is_behind_load = hosted_shard_.is_loading() && load_priority < priority;
	return is_in_storage(local_place, name) && (is_behind_load || reads.is_waiting_for_room(priority));
}

LocalValues::WillHoldKey LocalValues::make_will_hold_key(LocalPlace local_place) const
{
	switch (local_place) {
	case LocalPlace::stored_objects:
		return WillHoldKey{ .storage_version = stored_objects_.version() };
	case LocalPlace::logs:
		return WillHoldKey{ .storage_version = logs_.drop_version() + request_headers_.drop_version() };
	case LocalPlace::run:
		return WillHoldKey{ .shard = node_record_.shard,
			.is_loaded = node_record_.is_loaded,
			.has_request = lane_.loaded_request() != nullptr,
			.lane_record = lane_.record() };
	}
	return {};
}

// ---- bringing a value into memory for others

void LocalValues::record_ask(LocalPlace local_place, const ValueName &name, int32_t asker, Priority priority, Time now)
{
	switch (local_place) {
	case LocalPlace::stored_objects:
		range_reads_.queue_read(name, priority, now);
		break;
	case LocalPlace::logs:
		log_reads_.queue_read(whole_name(name), priority, now);
		break;
	case LocalPlace::run:
		if (is_in_storage(local_place, name))
			log_reads_.queue_read(name, priority, now);
		else if (on_demand_values_)
			on_demand_values_->record_ask(name, asker, now);
		break;
	}
}

void LocalValues::record_provided(
	LocalPlace local_place, const ValueName &name, int32_t asker, Priority priority, Time now)
{
	switch (local_place) {
	case LocalPlace::stored_objects:
		range_reads_.record_provided(name, priority, now);
		break;
	case LocalPlace::logs:
		log_reads_.record_provided(whole_name(name), priority, now);
		break;
	case LocalPlace::run:
		if (name.kind == ValueKind::table_rows)
			log_reads_.record_provided(name, priority, now);
		else if (on_demand_values_)
			on_demand_values_->record_ask(name, asker, now);
		break;
	}
}

// Table rows whose last token has come count as asked for at this moment: a node that left its ask here does not repeat
// it for that. Only a step waits for table rows, hence the priority.
void LocalValues::start_reads(Time now)
{
	if (on_demand_values_)
		for (const ValueName &rows : on_demand_values_->take_readable_rows())
			log_reads_.queue_read(rows, Priority::step, now);
	log_reads_.start_reads(now, env_.timing, env_.config.link, [&](const ValueName &name, Priority priority) {
		return (on_demand_values_ && on_demand_values_->start_rows_read(name, priority, storage_)) ||
			logs_.start_read(name, priority, storage_) || request_headers_.start_read(name, priority);
	});
	range_reads_.start_reads(now, env_.timing, env_.config.link,
		[&](const ValueName &range, Priority priority) { return start_range_read(range, priority); });
}

bool LocalValues::start_range_read(const ValueName &range, Priority priority)
{
	const uint64_t range_bytes = env_.config.range_bytes;
	const uint64_t offset = env_.config.range_offset(range.range());
	const uint64_t object_bytes = stored_objects_.bytes_of(range);
	if (offset >= object_bytes)
		return false;
	storage_.read_range(range, offset, static_cast<size_t>(std::min(range_bytes, object_bytes - offset)), priority);
	return true;
}

void LocalValues::finish_range_read(const ValueName &range, bool ok, std::vector<char> &&data, Time now)
{
	if (ok)
		range_reads_.finish_read(range, share(std::move(data)), now);
	else
		range_reads_.fail_read(range);
}

void LocalValues::finish_log_read(const ValueName &name, bool ok, std::vector<char> &&data, Time now)
{
	if (ok)
		log_reads_.finish_read(name, share(std::move(data)), now);
	else
		log_reads_.fail_read(name);
}

void LocalValues::finish_rows_read(const ValueName &rows, std::vector<char> &&data, Time now)
{
	log_reads_.finish_read(rows, share(std::move(data)), now);
}

// ---- memory budget

uint64_t LocalValues::max_read_bytes(const GroupConfig &group_config, uint64_t max_step_value_bytes)
{
	// ranges: step and extra_copy; logs: background, and extra_copy for the partial sums pulled with a snapshot
	const uint64_t quotas_of_ranges = group_config.snapshot_every > 0 ? 4 : 3;
	// logs and table rows: step and unpaired_step
	constexpr uint64_t quotas_of_step_values = 2;
	return quotas_of_ranges * ReadsForPeers::max_bytes(group_config.range_bytes) +
		quotas_of_step_values * ReadsForPeers::max_bytes(max_step_value_bytes);
}

}  // namespace protocol
