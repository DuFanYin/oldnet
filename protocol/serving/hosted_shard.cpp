#include "protocol/serving/hosted_shard.h"

#include <algorithm>

#include "protocol/serving/run_values.h"

namespace protocol {

// ---- the shard, and the weights the compute side has loaded

bool HostedShard::should_load() const
{
	return current_shard_ != no_shard && loaded_shard_ != current_shard_ && loading_shard_ != current_shard_ &&
		stores_weights(current_shard_);
}

void HostedShard::start_load(ComputeSide &compute)
{
	loading_shard_ = current_shard_;
	loaded_shard_ = no_shard;
	const int32_t stage = env_.layout.stage(current_shard_);
	tables_stage_at_load_ = stores_tables(stage) ? stage : no_stage;
	compute.load_shard(current_shard_, ++load_epoch_);
}

bool HostedShard::should_drop_load() const
{
	return loading_shard_ != no_shard && current_shard_ != no_shard && loading_shard_ != current_shard_ &&
		!stores_weights(current_shard_);
}

void HostedShard::drop_load(ComputeSide &compute)
{
	loading_shard_ = no_shard;
	load_epoch_++;  // an answer that is on its way changes nothing
	compute.drop_load();
}

bool HostedShard::finish_load(uint32_t of_epoch)
{
	if (of_epoch != load_epoch_)
		return false;
	loaded_shard_ = loading_shard_;
	loading_shard_ = no_shard;
	return true;
}

// ---- what the storage holds of weights and tables

// The numbers, of shards or of stages, whose objects of this kind are held.
static std::set<int32_t> held_numbers(const StoredObjects &stored_objects, ValueKind kind)
{
	std::set<int32_t> numbers;
	for (const auto &[object, bytes] : stored_objects.held())
		if (object.kind == kind)
			numbers.insert(object.stage_or_shard);
	return numbers;
}

std::set<int32_t> HostedShard::stored_shards() const { return held_numbers(stored_objects_, ValueKind::weights); }
std::set<int32_t> HostedShard::stored_tables() const { return held_numbers(stored_objects_, ValueKind::tables); }

StorageDiff HostedShard::storage_diff_for_steps() const
{
	const int32_t stage = env_.layout.stage(current_shard_);
	std::set<int32_t> tables = stored_tables();
	if (tables_stage_at_load_ == stage)
		tables.insert(stage);
	else
		tables.erase(stage);
	return env_.layout.make_storage_diff(env_.id, stored_shards(), tables);
}

// ---- pulling into the storage

std::optional<ValueName> HostedShard::choose_object_to_pull() const
{
	const bool is_shard_missing =
		current_shard_ != no_shard && loaded_shard_ != current_shard_ && !stores_weights(current_shard_);
	if (is_shard_missing && !is_pulling_own_shard())
		return weights_name(current_shard_, 0);
	if (pull_progress())
		return std::nullopt;
	for (int32_t shard : env_.layout.assigned_shards_by_node[env_.id])
		if (!stores_weights(shard))
			return weights_name(shard, 0);
	const std::set<int32_t> assigned_tables = env_.layout.assigned_tables(env_.id);
	const int32_t own_stage = current_shard_ != no_shard ? env_.layout.stage(current_shard_) : no_stage;
	if (assigned_tables.count(own_stage) && !stores_tables(own_stage))
		return tables_name(own_stage, 0);
	for (int32_t stage : assigned_tables)
		if (!stores_tables(stage))
			return tables_name(stage, 0);
	return std::nullopt;
}

bool HostedShard::start_pull()
{
	const std::optional<ValueName> object = choose_object_to_pull();
	if (!object)
		return false;
	if (pulled_object_)
		stored_objects_.give_up_pull(*pulled_object_);
	stored_objects_.start_pull(*object, env_.graph.stored_object_bytes(*object));
	pulled_object_ = object;
	return true;
}

bool HostedShard::is_pulling_own_shard() const
{
	return pull_progress() && current_shard_ != no_shard &&
		pull_progress()->object == weights_name(current_shard_, 0);
}

uint64_t HostedShard::max_memory_bytes(const GroupConfig &group_config)
{
	int32_t max_range_count = 0;  // of the largest object
	for (const ModelShape::StageShape &stage_shape : group_config.model.stages)
		max_range_count = std::max({ max_range_count, group_config.count_ranges(stage_shape.weights_bytes),
			group_config.count_ranges(stage_shape.tables_bytes) });
	const uint64_t written_bytes = (static_cast<uint64_t>(max_range_count) + 7) / 8;
	return static_cast<uint64_t>(StoredObjects::max_ranges_in_memory(group_config)) *
		(group_config.range_bytes + value_overhead_bytes) +
		written_bytes;
}

}  // namespace protocol
