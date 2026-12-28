#include "protocol/serving/hosted_shard.h"

#include <algorithm>

#include "protocol/serving/run_values.h"

namespace protocol {

// ---- the shard, and the weights the compute side has loaded

bool HostedShard::should_load() const
{
	const bool is_loading = loading_shard_ != no_shard;
	return !is_loading && current_shard_ != no_shard && loaded_shard_ != current_shard_ &&
		stored_shards_.count(current_shard_) > 0;
}

void HostedShard::start_load(ComputeSide &compute)
{
	loading_shard_ = current_shard_;
	loaded_shard_ = no_shard;
	const int stage = env_.layout.stage(current_shard_);
	tables_stage_at_load_ = stored_tables_.count(stage) > 0 ? stage : no_stage;
	compute.load_shard(current_shard_, ++load_epoch_);
}

bool HostedShard::finish_load(uint32_t of_epoch, bool ok)
{
	if (of_epoch != load_epoch_)
		return false;
	if (ok)
		loaded_shard_ = loading_shard_;
	else
		storage_version_ += stored_shards_.erase(loading_shard_);
	loading_shard_ = no_shard;
	return true;
}

// ---- what the storage holds

void HostedShard::restore(const std::set<int32_t> &shards, const std::set<int32_t> &stages)
{
	stored_shards_ = shards;
	stored_tables_ = stages;
}

bool HostedShard::stores_object(const ValueName &range) const
{
	if (range.kind == ValueKind::weights)
		return stored_shards_.count(range.shard()) > 0;
	return range.kind == ValueKind::tables && stored_tables_.count(range.stage()) > 0;
}

StorageDiff HostedShard::storage_diff_for_steps() const
{
	const int stage = env_.layout.stage(current_shard_);
	std::set<int32_t> tables = stored_tables_;
	if (tables_stage_at_load_ == stage)
		tables.insert(stage);
	else
		tables.erase(stage);
	return env_.layout.make_storage_diff(env_.id, stored_shards_, tables);
}

// ---- pulling into the storage

std::optional<ValueName> HostedShard::choose_object_to_pull() const
{
	const bool is_loading = loading_shard_ != no_shard;
	const bool is_shard_missing = !is_loading && current_shard_ != no_shard && loaded_shard_ != current_shard_ &&
		!stored_shards_.count(current_shard_);
	if (is_shard_missing && !is_pulling_own_shard())
		return weights_name(current_shard_, 0);
	if (pull_progress_)
		return std::nullopt;
	for (int32_t shard : env_.layout.assigned_shards_by_node[(size_t)env_.id])
		if (!stored_shards_.count(shard))
			return weights_name(shard, 0);
	const std::set<int32_t> assigned_tables = env_.layout.assigned_tables(env_.id);
	const int own_stage = current_shard_ != no_shard ? env_.layout.stage(current_shard_) : no_stage;
	if (assigned_tables.count(own_stage) && !stored_tables_.count(own_stage))
		return tables_name(own_stage, 0);
	for (int32_t stage : assigned_tables)
		if (!stored_tables_.count(stage))
			return tables_name(stage, 0);
	return std::nullopt;
}

bool HostedShard::start_pull()
{
	const std::optional<ValueName> object = choose_object_to_pull();
	if (!object)
		return false;
	const int32_t range_count = env_.graph.range_count(*object);
	pull_progress_ = PullProgress{ .object = *object,
		.range_count = range_count,
		.is_range_written = std::vector<bool>((size_t)range_count) };
	return true;
}

bool HostedShard::is_pulling_own_shard() const
{
	return pull_progress_ && current_shard_ != no_shard &&
		pull_progress_->object == weights_name(current_shard_, 0);
}

std::vector<ValueName> HostedShard::ranges_to_fetch(int max_ranges) const
{
	std::vector<ValueName> names;
	if (!pull_progress_)
		return names;
	const int waiting_ranges = (int)pull_progress_->writing_ranges.size();
	const int room = max_ranges - std::max(0, waiting_ranges - free_unwritten_ranges);
	for (int32_t range = 0; range < pull_progress_->range_count && (int)names.size() < room; range++)
		if (pull_progress_->is_range_missing(range)) {
			names.push_back(pull_progress_->object);
			names.back().step = range;
		}
	return names;
}

void HostedShard::write_range(const ValueName &range, std::vector<char> &&bytes, NodeStorage &storage)
{
	if (!pull_progress_ || pull_progress_->object != stored_object_name(range) ||
		!pull_progress_->is_range_missing(range.step))
		return;
	pull_progress_->writing_ranges.insert(range.step);
	storage.write_range(range, (uint64_t)range.step * env_.config.range_bytes, std::move(bytes));
}

void HostedShard::record_range_written(const ValueName &range, NodeStorage &storage)
{
	if (!pull_progress_ || pull_progress_->object != stored_object_name(range))
		return;
	pull_progress_->writing_ranges.erase(range.step);
	if (range.step >= 0 && range.step < pull_progress_->range_count && !pull_progress_->is_written(range.step)) {
		pull_progress_->is_range_written[(size_t)range.step] = true;
		pull_progress_->written_count++;
	}
	if (pull_progress_->written_count < pull_progress_->range_count)
		return;
	storage.record_object_stored(pull_progress_->object);
	const bool is_new = range.kind == ValueKind::weights ? stored_shards_.insert(range.shard()).second
							     : stored_tables_.insert(range.stage()).second;
	if (is_new)
		storage_version_++;
	pull_progress_.reset();
}

uint64_t HostedShard::max_memory_bytes(const GroupConfig &group_config)
{
	int32_t max_range_count = 0;  // of the largest object
	for (const ModelShape::StageShape &stage_shape : group_config.model.stages)
		max_range_count = std::max({ max_range_count, group_config.count_ranges(stage_shape.weights_bytes),
			group_config.count_ranges(stage_shape.tables_bytes) });
	const int ranges_in_memory = ranges_per_provider * group_config.link.max_providers() + free_unwritten_ranges;
	const uint64_t written_bytes = ((uint64_t)max_range_count + 7) / 8;
	return (uint64_t)ranges_in_memory * (group_config.range_bytes + value_overhead_bytes) + written_bytes;
}

}  // namespace protocol
