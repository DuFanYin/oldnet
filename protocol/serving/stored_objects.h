// What a node's storage holds whole and gives in ranges (is_range): weights, tables and snapshots, each an object named
// by its range 0; and what the node pulls into it. Which objects are to be there others decide (HostedShard,
// Snapshots). The ranges of a pull that is given up stay in memory until the storage has written them, and count on.
#pragma once
#include <bit>
#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <utility>
#include <vector>

#include "protocol/base/env.h"
#include "protocol/base/layout.h"
#include "protocol/base/memory.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/io/storage.h"

namespace protocol {

class StoredObjects {
public:
	// With this many ranges of an object waiting to be written the node asks for no new one: the one being written
	// and the next, so that the storage writes without a gap.
	static constexpr int32_t max_unwritten_ranges = 2;
	static constexpr int32_t free_unwritten_ranges = max_unwritten_ranges - 1;  // they take no room from new ones
	// Asked of one provider at a time: the one being sent and the next, so that its uplink does not go idle.
	static constexpr int32_t ranges_per_provider = 2;

	struct PullProgress {
		uint64_t number;  // which of this process's pulls it is. The storage's answers say it (RangeWritten)
		ValueName object;
		uint64_t bytes;  // of the whole object
		int32_t range_count;
		IndexedVector<bool> is_range_written;
		int32_t written_count = 0;
		std::set<int32_t> writing_ranges = {};  // handed to the storage, not yet written
		int32_t remaining_count() const
		{
			return range_count - written_count - common::narrow<int32_t>(writing_ranges.size());
		}
		bool is_written(int32_t range) const
		{
			return range >= 0 && range < range_count && is_range_written[range];
		}
		bool is_range_missing(int32_t range) const
		{
			return !is_written(range) && !writing_ranges.count(range);
		}
		// A range arrived. Returns whether it is missing, and then counts it as handed to the storage.
		bool start_write(int32_t range);
		// The storage has written a range. Returns whether every range is written now.
		bool record_written(int32_t range);
	};

	StoredObjects(const Env &env, NodeStorage &storage)
		: env_(env),
		  storage_(storage)
	{
	}

	// ---- what the storage holds whole
	struct HeldSnapshot {
		ValueName object;
		uint64_t bytes = 0;
	};
	// The snapshots of each request on each shard, the earliest step first.
	using SnapshotGroups = std::map<std::pair<RequestId, int32_t>, std::vector<HeldSnapshot>>;

	// As the process starts. It does not change the versions.
	void restore(const std::set<int32_t> &shards, const std::set<int32_t> &stages,
		const std::vector<StoredSnapshot> &snapshots = {});
	const std::map<ValueName, uint64_t> &held() const { return held_; }  // the weights and tables, with their sizes
	const SnapshotGroups &held_snapshots() const { return held_snapshots_; }
	// Those of one request on one shard (empty: none).
	std::span<const HeldSnapshot> held_snapshots_of(const RequestId &request, int32_t shard) const;
	// Whether it holds the object that `range` is of, and that object's size (0: it does not).
	bool holds(const ValueName &range) const { return find_held(stored_object_name(range)) != nullptr; }
	uint64_t bytes_of(const ValueName &range) const;
	// record_stored: the storage has the object, and only the record changes. drop_snapshot: the storage
	// deletes it too.
	void record_stored(const ValueName &object, uint64_t bytes);
	void drop_snapshot(const ValueName &object);
	// Grow by one with each change of what it holds: of any object, and of the weights and tables alone, which the
	// other nodes are told of (HostedShard::storage_diff).
	uint64_t version() const { return version_; }
	uint64_t weights_and_tables_version() const { return weights_and_tables_version_; }

	// ---- pulling into the storage
	void start_pull(const ValueName &object, uint64_t bytes);
	// Ends a pull that is not finished. The storage drops what was written of the object.
	void give_up_pull(const ValueName &object);
	const PullProgress *find_pull(const ValueName &object) const;  // nullptr: it is not being pulled
	// The latest step of which a snapshot of the request on the shard is being pulled (no_step: none).
	int32_t pulled_snapshot_step(const RequestId &request, int32_t shard) const;
	// The ranges to ask for now, the lowest missing first: max_ranges, less one for each range beyond
	// free_unwritten_ranges that waits to be written, of this pull or of one given up.
	std::vector<ValueName> ranges_to_fetch(const PullProgress &pull, int max_ranges) const;
	// Hands a range that arrived to the storage, if it is missing and of an object being pulled. priority: of the
	// write.
	void write_range(const ValueName &range, std::vector<char> &&bytes, Priority priority);
	// The storage has written a range. With the last one of a pull that goes on, the storage holds the object.
	void record_range_written(const RangeWritten &written);
	// The ranges handed to the storage and not yet written, each as a whole range; those of pulls given up too.
	uint64_t unwritten_bytes() const;

	// The most ranges of one object being pulled that are in memory: ranges_per_provider from each provider, and
	// those that wait without taking room.
	static int32_t max_ranges_in_memory(const GroupConfig &group_config)
	{
		return ranges_per_provider * group_config.link.max_providers() + free_unwritten_ranges;
	}
	// Memory budget of the entries: the weights and tables that the layout has a node store, the weights of the
	// shard it is on, and `snapshot_count` snapshots of each of those shards, each object counted as one entry of a
	// table (entry_bytes). The snapshots of a request on a shard take one entry and an array, which is no more
	// (snapshot_group_bytes; Node's budget checks it for the count it gives).
	static uint64_t max_memory_bytes(const Layout &layout, uint64_t snapshot_count);
	static constexpr uint64_t entry_bytes = tree_entry_bytes<std::pair<const ValueName, uint64_t>>;
	static constexpr uint64_t snapshot_group_bytes(uint64_t count)
	{
		return tree_entry_bytes<SnapshotGroups::value_type> +
			allocated_bytes(std::bit_ceil(count) * sizeof(HeldSnapshot));
	}

private:
	const uint64_t *find_held(const ValueName &object) const;  // its size (nullptr: it is not held)
	bool add_held(const ValueName &object, uint64_t bytes);    // false: it was held already
	bool remove_held(const ValueName &object);                 // false: it was not held

	const Env &env_;
	NodeStorage &storage_;
	std::map<ValueName, uint64_t> held_;  // the size of each
	SnapshotGroups held_snapshots_;
	std::map<ValueName, PullProgress> pulls_;  // by object
	uint64_t pull_count_ = 0;                  // the pulls begun
	// The ranges that pulls given up handed to the storage, and that it has not written yet.
	int32_t given_up_unwritten_ranges_ = 0;
	uint64_t version_ = 0, weights_and_tables_version_ = 0;
};

}  // namespace protocol
