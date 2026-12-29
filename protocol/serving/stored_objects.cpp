#include "protocol/serving/stored_objects.h"

#include <algorithm>
#include <utility>

#include "protocol/base/memory.h"

namespace protocol {

// ---- what the storage holds whole

void StoredObjects::restore(
	const std::set<int32_t> &shards, const std::set<int32_t> &stages, const std::vector<StoredSnapshot> &snapshots)
{
	held_.clear();
	for (int32_t shard : shards)
		held_[weights_name(shard, 0)] = env_.graph.stored_object_bytes(weights_name(shard, 0));
	for (int32_t stage : stages)
		held_[tables_name(stage, 0)] = env_.graph.stored_object_bytes(tables_name(stage, 0));
	for (const StoredSnapshot &stored : snapshots)
		held_[stored.snapshot] = stored.bytes;
}

uint64_t StoredObjects::bytes_of(const ValueName &range) const
{
	const auto held = held_.find(stored_object_name(range));
	return held != held_.end() ? held->second : 0;
}

std::vector<int32_t> StoredObjects::held_snapshot_steps(const RequestId &request, int32_t shard) const
{
	std::vector<int32_t> steps;
	for (const auto &[object, bytes] : held_)
		if (is_snapshot(object) && object.request == request && object.shard() == shard)
			steps.push_back(object.step);
	std::ranges::sort(steps);
	return steps;
}

void StoredObjects::record_stored(const ValueName &object, uint64_t bytes)
{
	if (!held_.try_emplace(object, bytes).second)
		return;
	version_++;
	if (!is_snapshot(object))
		weights_and_tables_version_++;
}

void StoredObjects::drop(const ValueName &object)
{
	if (held_.erase(object) == 0)
		return;
	storage_.drop_object(object);
	version_++;
	if (!is_snapshot(object))
		weights_and_tables_version_++;
}

// ---- pulling into the storage

bool StoredObjects::PullProgress::start_write(int32_t range)
{
	if (!is_range_missing(range))
		return false;
	writing_ranges.insert(range);
	return true;
}

bool StoredObjects::PullProgress::record_written(int32_t range)
{
	writing_ranges.erase(range);
	if (range >= 0 && range < range_count && !is_written(range)) {
		is_range_written[range] = true;
		written_count++;
	}
	return written_count >= range_count;
}

void StoredObjects::start_pull(const ValueName &object, uint64_t bytes)
{
	if (pulls_.contains(object))
		return;
	const int32_t range_count = env_.config.count_ranges(bytes);
	pulls_.try_emplace(object,
		PullProgress{ .number = ++pull_count_,
			.object = object,
			.bytes = bytes,
			.range_count = range_count,
			.is_range_written = IndexedVector<bool>(range_count) });
}

void StoredObjects::give_up_pull(const ValueName &object)
{
	const auto pull = pulls_.find(object);
	if (pull == pulls_.end())
		return;
	given_up_unwritten_ranges_ += common::narrow<int32_t>(pull->second.writing_ranges.size());
	pulls_.erase(pull);
	storage_.drop_written_ranges(object);
}

const StoredObjects::PullProgress *StoredObjects::find_pull(const ValueName &object) const
{
	const auto pull = pulls_.find(object);
	return pull != pulls_.end() ? &pull->second : nullptr;
}

int32_t StoredObjects::pulled_snapshot_step(const RequestId &request, int32_t shard) const
{
	int32_t step = no_step;
	for (const auto &[object, pull] : pulls_)
		if (is_snapshot(object) && object.request == request && object.shard() == shard)
			step = std::max(step, object.step);
	return step;
}

std::vector<ValueName> StoredObjects::ranges_to_fetch(const PullProgress &pull, int max_ranges) const
{
	std::vector<ValueName> ranges;
	const int waiting_ranges = common::narrow<int>(pull.writing_ranges.size()) + given_up_unwritten_ranges_;
	const int room = max_ranges - std::max(0, waiting_ranges - free_unwritten_ranges);
	for (int32_t range = 0; range < pull.range_count && static_cast<int>(ranges.size()) < room; range++)
		if (pull.is_range_missing(range))
			ranges.push_back(range_name(pull.object, range));
	return ranges;
}

void StoredObjects::write_range(const ValueName &range, std::vector<char> &&bytes)
{
	const auto pull = pulls_.find(stored_object_name(range));
	if (pull == pulls_.end() || !pull->second.start_write(range.range()))
		return;
	storage_.write_range(range, env_.config.range_offset(range.range()), std::move(bytes), pull->second.number);
}

void StoredObjects::record_range_written(const RangeWritten &written)
{
	const auto pull = pulls_.find(stored_object_name(written.range));
	if (pull == pulls_.end() || pull->second.number != written.pull) {
		// It is of a pull that was given up: what was written of that is dropped.
		if (given_up_unwritten_ranges_ > 0)
			given_up_unwritten_ranges_--;
		return;
	}
	if (!pull->second.record_written(written.range.range()))
		return;
	const ValueName object = pull->first;
	const uint64_t bytes = pull->second.bytes;
	pulls_.erase(pull);
	storage_.record_object_stored(object);
	record_stored(object, bytes);
}

uint64_t StoredObjects::unwritten_bytes() const
{
	uint64_t ranges = static_cast<uint64_t>(given_up_unwritten_ranges_);
	for (const auto &[object, pull] : pulls_)
		ranges += pull.writing_ranges.size();
	return ranges * env_.config.range_bytes;
}

// ---- memory budget

uint64_t StoredObjects::max_memory_bytes(const Layout &layout, uint64_t snapshot_count)
{
	size_t most_stored_shards = 0;
	for (const std::set<int32_t> &shards : layout.assigned_shards_by_node)
		most_stored_shards = std::max(most_stored_shards, shards.size());
	constexpr uint64_t weights = 1;
	const uint64_t objects = (most_stored_shards + 1) * (weights + snapshot_count) + layout.table_stages.size();
	return objects * tree_entry_bytes<std::pair<const ValueName, uint64_t>>;
}

}  // namespace protocol
