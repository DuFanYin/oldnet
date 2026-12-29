// The shard a node serves: which shard it is on, which shard's weights the compute side has loaded, which weights and
// tables the storage holds, and which object the node is pulling into it. It knows nothing of requests.
#pragma once
#include <cstdint>
#include <optional>
#include <set>
#include <vector>

#include "protocol/base/env.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/io/compute.h"
#include "protocol/io/storage.h"

namespace protocol {

class HostedShard {
public:
	// With this many ranges waiting to be written, the node asks for no new one. Two: the one being written and the
	// next, so that the storage writes without a gap.
	static constexpr int32_t max_unwritten_ranges = 2;
	// How many ranges may wait to be written without taking room from new ones (ranges_to_fetch).
	static constexpr int32_t free_unwritten_ranges = max_unwritten_ranges - 1;
	// How many ranges are asked of one provider at a time. Two: the one being sent and the next, so that the
	// provider's uplink does not go idle between them.
	static constexpr int32_t ranges_per_provider = 2;

	// The pull of one stored object, a shard's weights or a stage's tables, into the storage.
	struct PullProgress {
		ValueName object;  // named by its range 0 (stored_object_name)
		int32_t range_count = 0;
		std::vector<bool> is_range_written = {};
		int32_t written_count = 0;
		std::set<int32_t> writing_ranges = {};  // handed to the storage, not yet written
		int32_t remaining_count() const { return range_count - written_count - (int32_t)writing_ranges.size(); }
		bool is_written(int32_t range) const
		{
			return range >= 0 && range < range_count && is_range_written[(size_t)range];
		}
		bool is_range_missing(int32_t range) const
		{
			return !is_written(range) && !writing_ranges.count(range);
		}
	};

	explicit HostedShard(const Env &env)
		: env_(env)
	{
	}

	// ---- the shard, and the weights the compute side has loaded
	int32_t current_shard() const { return current_shard_; }  // no_shard: none
	void move_to_shard(int32_t shard) { current_shard_ = shard; }
	int32_t loaded_shard() const { return loaded_shard_; }  // no_shard: none, or a load is under way
	// Grows by one with each load. The compute side's answers carry the epoch they were asked in.
	uint32_t load_epoch() const { return load_epoch_; }
	// Whether the compute side has the current shard's weights. False during any load.
	bool is_loaded() const { return current_shard_ != no_shard && loaded_shard_ == current_shard_; }
	// Whether to load the current shard's weights now: the storage holds them, and the compute side neither has them
	// nor is loading them. A load of another shard that is under way is replaced: the node has left that shard, and
	// would wait for a read that nobody needs.
	bool should_load() const;
	// Loads the current shard's weights, in a new load epoch. The caller checks should_load() first, and drops the
	// run's KV cache, which the compute side loses with a load.
	void start_load(ComputeSide &compute);
	// Takes the compute side's answer that a load is done. False: a later load has begun, and nothing changes.
	bool finish_load(uint32_t of_epoch);

	// ---- what the storage holds
	// What the storage holds at process start. It does not change storage_version.
	void restore(const std::set<int32_t> &shards, const std::set<int32_t> &stages);
	const std::set<int32_t> &stored_shards() const { return stored_shards_; }  // the shards whose weights it holds
	const std::set<int32_t> &stored_tables() const { return stored_tables_; }  // the stages whose tables it holds
	// Grows by one with each later change of stored_shards or stored_tables. Cached results use it as a key.
	uint64_t storage_version() const { return storage_version_; }
	// Whether the storage holds the whole object that `range` belongs to.
	bool stores_object(const ValueName &range) const;
	// How the storage differs from what the layout assigns to this node.
	StorageDiff storage_diff() const
	{
		return env_.layout.make_storage_diff(env_.id, stored_shards_, stored_tables_);
	}
	// The same, but the tables of the current shard's stage count as stored only if they were when the last load
	// began, and that load was of this stage: only then does the compute side read the steps' table rows itself.
	// Requires a current shard.
	StorageDiff storage_diff_for_steps() const;

	// ---- pulling into the storage
	// Starts the next pull and returns true, if there is one to start. The node pulls one object at a time, in this
	// order:
	// - the current shard's weights, which interrupt any other pull (the interrupted object is pulled again later,
	//   from its first range);
	// - the other shards the layout assigns to the node, by shard number;
	// - the tables the layout assigns to the node, those of its own stage first.
	bool start_pull();
	const std::optional<PullProgress> &pull_progress() const { return pull_progress_; }
	bool is_pulling_own_shard() const;
	// The ranges to ask for now, the lowest missing ones first: `max_ranges` of them, less one for each range
	// beyond free_unwritten_ranges that waits to be written. So at most max_ranges + free_unwritten_ranges ranges
	// are on their way or waiting, and no range that is on its way is given up.
	std::vector<ValueName> ranges_to_fetch(int max_ranges) const;
	// Hands a range that arrived to the storage, if it is missing and belongs to the object being pulled.
	void write_range(const ValueName &range, std::vector<char> &&bytes, NodeStorage &storage);
	// The storage has written a range. Once every range of the object being pulled is written, the storage holds
	// the object, and the pull ends.
	void record_range_written(const ValueName &range, NodeStorage &storage);

	// Memory budget: the ranges on their way or waiting to be written (ranges_to_fetch, with ranges_per_provider
	// ranges from each of Link::max_providers nodes), and one bit per range of the largest object
	// (PullProgress::is_range_written).
	static uint64_t max_memory_bytes(const GroupConfig &group_config);

private:
	// The object to start pulling now (nullopt: none, or the current pull goes on).
	std::optional<ValueName> choose_object_to_pull() const;

	const Env &env_;
	int32_t current_shard_ = no_shard;
	int32_t loaded_shard_ = no_shard;
	int32_t loading_shard_ = no_shard;  // no_shard: no load is under way
	uint32_t load_epoch_ = 0;
	std::set<int32_t> stored_shards_;
	std::set<int32_t> stored_tables_;
	uint64_t storage_version_ = 0;
	// The stage whose table rows the compute side reads itself: the loading shard's stage, if the storage held its
	// tables when the last load began (no_stage: it did not, or nothing was loaded yet).
	int tables_stage_at_load_ = no_stage;
	std::optional<PullProgress> pull_progress_;
};

}  // namespace protocol
