#include "protocol/serving/stored_objects.h"

#include <algorithm>
#include <utility>

#include "common/find_in.h"

namespace protocol {

// ---- what the storage holds whole

void StoredObjects::restore(
	const std::set<int32_t> &shards, const std::set<int32_t> &stages, const std::vector<StoredSnapshot> &snapshots)
{
	held_.clear();
	held_snapshots_.clear();
	for (int32_t shard : shards)
		held_[weights_name(shard, 0)] = env_.graph.stored_object_bytes(weights_name(shard, 0));
	for (int32_t stage : stages)
		held_[tables_name(stage, 0)] = env_.graph.stored_object_bytes(tables_name(stage, 0));
	for (const StoredSnapshot &stored : snapshots)
		add_held(stored.snapshot, stored.bytes);
}

std::span<const StoredObjects::HeldSnapshot> StoredObjects::held_snapshots_of(
	const RequestId &request, int32_t shard) const
{
	const std::vector<HeldSnapshot> *group = common::find_in(held_snapshots_, std::pair(request, shard));
	return group ? std::span<const HeldSnapshot>(*group) : std::span<const HeldSnapshot>();
}

const uint64_t *StoredObjects::find_held(const ValueName &object) const
{
	if (!is_snapshot(object))
		return common::find_in(held_, object);
	for (const HeldSnapshot &held : held_snapshots_of(object.request, object.shard()))
		if (held.object == object)
			return &held.bytes;
	return nullptr;
}

uint64_t StoredObjects::bytes_of(const ValueName &range) const
{
	const uint64_t *bytes = find_held(stored_object_name(range));
	return bytes ? *bytes : 0;
}

bool StoredObjects::add_held(const ValueName &object, uint64_t bytes)
{
	if (!is_snapshot(object))
		return held_.try_emplace(object, bytes).second;
	if (find_held(object))
		return false;
	std::vector<HeldSnapshot> &group = held_snapshots_[{ object.request, object.shard() }];
	const auto step_of = [](const HeldSnapshot &held) { return held.object.step; };
	group.insert(std::ranges::lower_bound(group, object.step, {}, step_of), HeldSnapshot{ object, bytes });
	return true;
}

bool StoredObjects::remove_held(const ValueName &object)
{
	if (!is_snapshot(object))
		return held_.erase(object) > 0;
	const auto group = held_snapshots_.find({ object.request, object.shard() });
	if (group == held_snapshots_.end())
		return false;
	const bool was_held =
		std::erase_if(group->second, [&](const HeldSnapshot &held) { return held.object == object; }) > 0;
	if (group->second.empty())
		held_snapshots_.erase(group);
	return was_held;
}

void StoredObjects::record_stored(const ValueName &object, uint64_t bytes)
{
	if (!add_held(object, bytes))
		return;
	version_++;
	if (!is_snapshot(object))
		weights_and_tables_version_++;
}

void StoredObjects::drop_snapshot(const ValueName &object)
{
	if (!remove_held(object))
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
	return objects * entry_bytes;
}

}  // namespace protocol
