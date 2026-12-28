#include "protocol/exchange/local_values.h"

#include <algorithm>
#include <memory>
#include <utility>

namespace protocol {

LocalValues::LocalValues(const Env &env, const Lane &lane, RequestHeaders &headers, Logs &logs,
	const HostedShard &hosted_shard, const Placement &placement, NodeStorage &storage, ChangeList &changes)
	: env_(env),
	  lane_(lane),
	  request_headers_(headers),
	  logs_(logs),
	  hosted_shard_(hosted_shard),
	  placement_(placement),
	  storage_(storage),
	  weight_reads_(env.config.range_bytes, changes.weights_read_for_peers),
	  log_reads_(env.config.range_bytes, changes.logs_read_for_peers)
{
}

// ---- which store takes an arriving value

bool accepts_name(LocalStore store, const ValueName &name, const Lane &lane, const RequestHeaders &headers)
{
	switch (store) {
	case LocalStore::weights:
		return !name.request;
	case LocalStore::logs:
		return is_request_or_token(name) && !headers.is_in_storage(name);
	case LocalStore::run: {
		const bool is_lane_request = name.request && lane.run() && lane.request() == name.request;
		return is_lane_request && !lane.find_value(name) && !headers.is_in_storage(name);
	}
	}
	return false;
}

// ---- where a value is

std::optional<LocalStore> LocalValues::find_store(const ValueName &name) const
{
	if (!name.request)
		return is_stored_object(name) ? std::optional(LocalStore::weights) : std::nullopt;
	const bool is_lane_request = lane_.run() && lane_.request() == name.request;
	if (is_lane_request && (find_run_bytes(name) || is_in_storage(LocalStore::run, name)))
		return LocalStore::run;
	const bool is_in_logs = log_reads_.has_bytes(whole_name(name)) || is_in_storage(LocalStore::logs, name);
	if (is_in_logs)
		return LocalStore::logs;
	return is_lane_request ? std::optional(LocalStore::run) : std::nullopt;
}

RunValues::Bytes LocalValues::find_bytes(LocalStore store, const ValueName &name, Priority priority) const
{
	switch (store) {
	case LocalStore::weights:
		return weight_reads_.find_bytes(name, priority);
	case LocalStore::logs:
		return find_log_bytes(name, priority);
	case LocalStore::run:
		if (const RunValues::Bytes bytes = find_run_bytes(name))
			return bytes;
		return name.kind == ValueKind::table_rows ? log_reads_.find_bytes(name, priority) : nullptr;
	}
	return nullptr;
}

RunValues::Bytes LocalValues::find_run_bytes(const ValueName &name) const
{
	if (!lane_.run())
		return nullptr;
	if (RunValues::Bytes bytes = request_headers_.find_value(name))
		return bytes;
	if (RunValues::Bytes bytes = lane_.run()->values.share_bytes(name))
		return bytes;
	if (std::optional<std::vector<char>> slice = lane_.find_slice(name))
		return std::make_shared<const std::vector<char>>(std::move(*slice));
	return nullptr;
}

// The slice shares the whole value, so ReadsForPeers holds that until the last piece of the slice has left.
RunValues::Bytes LocalValues::find_log_bytes(const ValueName &name, Priority priority) const
{
	const RunValues::Bytes whole = log_reads_.find_bytes(whole_name(name), priority);
	if (!whole || !name.is_slice())
		return whole;
	std::optional<std::vector<char>> slice = env_.graph.cut_slice(name, *whole);
	if (!slice)
		return nullptr;
	return RunValues::Bytes(new const std::vector<char>(std::move(*slice)),
		[whole](const std::vector<char> *bytes) { delete bytes; });
}

bool LocalValues::is_in_storage(LocalStore store, const ValueName &name) const
{
	switch (store) {
	case LocalStore::weights:
		return hosted_shard_.stores_object(name);
	case LocalStore::logs:
		return logs_.find_log_with(whole_name(name)) != nullptr || request_headers_.is_in_storage(name);
	case LocalStore::run:
		return on_demand_values_ && on_demand_values_->can_read_rows(name);
	}
	return false;
}

bool LocalValues::can_produce_on_demand(LocalStore store, const ValueName &name) const
{
	return store == LocalStore::run && on_demand_values_ && on_demand_values_->can_produce(name) &&
		hosted_shard_.loaded_shard() == hosted_shard_.current_shard();
}

bool LocalValues::will_hold(LocalStore store, const NodeRecord &node_record, const ValueName &name) const
{
	if (is_in_storage(store, name))
		return true;
	return store == LocalStore::run && on_demand_values_ &&
		(on_demand_values_->can_produce(name) || on_demand_values_->lacks_row_tokens(name) ||
			env_.graph.will_produce(env_.id, node_record, lane_.record(), name));
}

LocalValues::WillHoldKey LocalValues::make_will_hold_key(LocalStore store, const NodeRecord &node_record) const
{
	switch (store) {
	case LocalStore::weights:
		return WillHoldKey{ .storage_version = hosted_shard_.storage_version() };
	case LocalStore::logs:
		return WillHoldKey{ .storage_version = logs_.drop_version() + request_headers_.drop_version() };
	case LocalStore::run:
		return WillHoldKey{ .shard = node_record.shard,
			.is_loaded = node_record.is_loaded,
			.has_request = lane_.loaded_request() != nullptr,
			.lane_record = lane_.record(),
			.placement_version = placement_.version() };
	}
	return {};
}

// ---- bringing a value into memory for others

void LocalValues::request_value(LocalStore store, const ValueName &name, int32_t asker, Priority priority, uint64_t now)
{
	switch (store) {
	case LocalStore::weights:
		weight_reads_.request_read(name, priority, now);
		break;
	case LocalStore::logs:
		log_reads_.request_read(whole_name(name), priority, now);
		break;
	case LocalStore::run:
		if (is_in_storage(store, name))
			log_reads_.request_read(name, priority, now);
		else if (on_demand_values_)
			on_demand_values_->record_ask(name, asker, now);
		break;
	}
}

void LocalValues::record_provided(
	LocalStore store, const ValueName &name, int32_t asker, Priority priority, uint64_t now)
{
	switch (store) {
	case LocalStore::weights:
		weight_reads_.record_provided(name, priority, now);
		break;
	case LocalStore::logs:
		log_reads_.record_provided(whole_name(name), priority, now);
		break;
	case LocalStore::run:
		if (name.kind == ValueKind::table_rows)
			log_reads_.record_provided(name, priority, now);
		else if (on_demand_values_)
			on_demand_values_->record_ask(name, asker, now);
		break;
	}
}

// Table rows whose last token has come count as asked for at this moment: a node that left its ask here does not repeat
// it for that. Only a step waits for table rows, hence the priority.
void LocalValues::start_reads(uint64_t now)
{
	if (on_demand_values_)
		for (const ValueName &rows : on_demand_values_->take_readable_rows())
			log_reads_.request_read(rows, Priority::step, now);
	log_reads_.start_reads(now, env_.timing, env_.config.link, [&](const ValueName &name) {
		return (on_demand_values_ && on_demand_values_->start_rows_read(name, storage_)) ||
			logs_.start_read(name, /*is_for_step=*/false, storage_) ||
			request_headers_.start_read(name, /*is_for_step=*/false);
	});
	weight_reads_.start_reads(
		now, env_.timing, env_.config.link, [&](const ValueName &range) { return start_weights_read(range); });
}

bool LocalValues::start_weights_read(const ValueName &range)
{
	const uint64_t range_bytes = env_.config.range_bytes;
	const uint64_t offset = (uint64_t)range.step * range_bytes;
	const uint64_t object_bytes = env_.graph.stored_object_bytes(range);
	if (!hosted_shard_.stores_object(range) || offset >= object_bytes)
		return false;
	storage_.read_range(range, offset, (size_t)std::min(range_bytes, object_bytes - offset));
	return true;
}

void LocalValues::finish_weights_read(const ValueName &range, bool ok, std::vector<char> &&data, uint64_t now)
{
	if (ok)
		weight_reads_.finish_read(range, std::make_shared<const std::vector<char>>(std::move(data)), now);
	else
		weight_reads_.fail_read(range);
}

void LocalValues::finish_log_read(const ValueName &name, bool ok, std::vector<char> &&data, uint64_t now)
{
	if (ok)
		log_reads_.finish_read(name, std::make_shared<const std::vector<char>>(std::move(data)), now);
	else
		log_reads_.fail_read(name);
}

void LocalValues::finish_rows_read(const ValueName &rows, std::vector<char> &&data, uint64_t now)
{
	log_reads_.finish_read(rows, std::make_shared<const std::vector<char>>(std::move(data)), now);
}

// ---- memory budget

uint64_t LocalValues::max_read_bytes(const GroupConfig &group_config)
{
	constexpr uint64_t tables = 2;  // weights, logs
	// weights: background and extra_copy; logs and table rows: step and background
	constexpr uint64_t priorities_used = 2;
	return tables * priorities_used * ReadsForPeers::values_per_priority *
		(group_config.range_bytes + value_overhead_bytes);
}

}  // namespace protocol
