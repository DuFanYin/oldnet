#include "protocol/node/state.h"

#include <algorithm>

namespace protocol {

namespace {

NodeEvent make_pulled_event(const NodeState::PullState &pull)
{
	return { "pulled", { { "shard", pull.shard }, { "done", pull.written_count }, { "of", pull.range_count } } };
}

int tenths(const NodeState::PullState &pull)
{
	return pull.range_count > 0 ? 10 * pull.written_count / pull.range_count : 0;
}

bool has_stored(const NodeState &state, int32_t shard)
{
	return std::binary_search(state.stored_shards.begin(), state.stored_shards.end(), shard);
}

}  // namespace

std::vector<NodeEvent> events_between(const NodeState &before, const NodeState &after)
{
	std::vector<NodeEvent> events;
	if (after == before)
		return events;
	if (after.shard != before.shard)
		events.push_back({ "assigned", { { "shard", after.shard }, { "was", before.shard } } });

	const bool is_same_pull = after.pull && before.pull && after.pull->shard == before.pull->shard;
	if (before.pull && !is_same_pull) {
		// The earlier pull is over. If the storage holds that shard now, its last range was written.
		const auto &[shard, written_count, range_count] = *before.pull;
		if (has_stored(after, shard) && !has_stored(before, shard))
			events.push_back(make_pulled_event(
				{ .shard = shard, .written_count = range_count, .range_count = range_count }));
	}
	if (after.stored_shards != before.stored_shards || after.stored_tables != before.stored_tables)
		events.push_back(
			{ "storage", { { "shards", after.stored_shards }, { "tables", after.stored_tables } } });
	if (after.pull && (!is_same_pull || tenths(*after.pull) != tenths(*before.pull)))
		events.push_back(make_pulled_event(*after.pull));
	if (after.is_loaded && (!before.is_loaded || after.shard != before.shard))
		events.push_back({ "ready", { { "shard", after.shard } } });

	const bool is_same_request = after.request == before.request;
	if (!is_same_request) {
		const auto &[requester, number] = after.request;
		events.push_back({ "request_started", { { "requester", requester }, { "request", number } } });
	}
	// The lane record is compared with that of the same KV cache. A new KV cache is compared with an empty record.
	const bool is_same_cache = is_same_request && after.kv_cache_version == before.kv_cache_version;
	if (is_same_request && !is_same_cache && before.lane_record.kv_cache_step != no_step)
		events.push_back({ "dropped", { { "cache", before.lane_record.kv_cache_step } } });
	const LaneRecord record_before = is_same_cache ? before.lane_record : LaneRecord{};
	// The all-reduce the same step waited at before. A step that is over or cut short took its wait with it.
	const bool is_same_step = record_before.computing_step != no_step &&
		after.lane_record.computing_step == record_before.computing_step;
	const int32_t waited_at = is_same_step ? before.waiting_allreduce : NodeState::no_allreduce;
	if (waited_at != NodeState::no_allreduce && after.waiting_allreduce != waited_at)
		events.push_back({ "allreduce_done",
			{ { "step", after.lane_record.computing_step }, { "allreduce", waited_at } } });
	if (after.lane_record.kv_cache_step >= 0 && after.lane_record.kv_cache_step > record_before.kv_cache_step) {
		const bool is_installed = after.installed_step == after.lane_record.kv_cache_step;
		events.push_back(
			{ is_installed ? "installed" : "step_done", { { "step", after.lane_record.kv_cache_step } } });
	}
	if (after.lane_record.computing_step != no_step &&
		after.lane_record.computing_step != record_before.computing_step)
		events.push_back({ "step_started", { { "step", after.lane_record.computing_step } } });
	if (after.waiting_allreduce != NodeState::no_allreduce && after.waiting_allreduce != waited_at)
		events.push_back({ "allreduce_started",
			{ { "step", after.lane_record.computing_step }, { "allreduce", after.waiting_allreduce } } });
	return events;
}

}  // namespace protocol
