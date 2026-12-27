// The shard a node serves: which shard it is on, whether the compute side has that shard's weights loaded, which
// weights and tables the node's storage holds, and what the node is pulling into its storage. This class knows nothing
// of requests: the caller must drop the KV cache before start_load.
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
	// Once this many ranges have arrived and are not yet written, the node asks for no new range. Two: the one
	// being written and the next one, so that the storage writes without a gap. More would take more memory and
	// pull no faster.
	static constexpr int32_t max_unwritten_ranges = 2;
	// This many of them may wait to be written and take no room from new ones: with one more they are the most.
	static constexpr int32_t free_unwritten_ranges = max_unwritten_ranges - 1;
	// How many ranges the node asks of one provider at a time. Two: the one being sent and the next one, so that
	// the provider's uplink does not go idle between them.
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
	int32_t current_shard() const { return current_shard_; }       // no_shard: none
	void move_to_shard(int32_t shard) { current_shard_ = shard; }  // the only place it is assigned
	int32_t loaded_shard() const { return loaded_shard_; }         // no_shard: none, or a load is under way
	// Grows by one with each load. The compute side's answers carry the epoch they were asked in.
	uint32_t load_epoch() const { return load_epoch_; }
	// Whether the compute side has the current shard's weights. False while a load is under way.
	bool is_loaded() const { return current_shard_ != no_shard && loaded_shard_ == current_shard_; }
	// Whether to load the current shard's weights now: the storage holds them, the compute side does not have them,
	// and no load is under way.
	bool should_load() const;
	// Starts loading the current shard's weights, in a new load epoch.
	void start_load(ComputeSide &compute);
	// Takes the compute side's answer to a load. Returns false if that load is of an earlier epoch; then nothing
	// changes. If the load failed, the storage does not hold the weights after all, and the node pulls them again.
	bool finish_load(uint32_t of_epoch, bool ok);

	// ---- what the storage holds
	// Called at process start: the storage holds these shards' weights and these stages' tables.
	void restore(const std::set<int32_t> &shards, const std::set<int32_t> &stages);
	const std::set<int32_t> &stored_shards() const { return stored_shards_; }  // the shards whose weights it holds
	const std::set<int32_t> &stored_tables() const { return stored_tables_; }  // the stages whose tables it holds
	// Grows by one with each change of stored_shards or stored_tables. Cached results use it as a key.
	uint64_t storage_version() const { return storage_version_; }
	// Whether the storage holds the whole object that `range` belongs to.
	bool stores_object(const ValueName &range) const;
	// How the storage differs from what the layout assigns to this node.
	StorageDiff storage_diff() const
	{
		return env_.layout.make_storage_diff(env_.id, stored_shards_, stored_tables_);
	}
	// The same, but the tables of the current shard's stage count as stored only if they were stored when the
	// weights were loaded. The node's own steps go by this one, because the compute side reads table rows itself
	// only in that case.
	StorageDiff storage_diff_for_steps() const;

	// ---- pulling into the storage
	// Starts the next pull, if there is one to start, and returns whether it did. The node pulls one object at a
	// time, in this order:
	// - the current shard's weights, which interrupt any other pull (the interrupted object is pulled again later,
	//   from its first range);
	// - the other shards the layout assigns to the node, by shard number;
	// - the tables the layout assigns to the node, those of its own stage first.
	// It pulls what the layout assigns whatever shard it is on. Its steps need only the current shard's weights:
	// until the tables are here, other nodes provide the table rows.
	bool start_pull();
	const std::optional<PullProgress> &pull_progress() const { return pull_progress_; }
	// Whether the object being pulled is the current shard's weights.
	bool is_pulling_own_shard() const;
	// The ranges to ask for now, the lowest missing ones first: `max_ranges` of them, less one for each range
	// beyond free_unwritten_ranges that waits to be written. So past that bound a range that arrives makes no room
	// for a new one, a range that is written makes room again, and a range already on its way is never given up. On
	// their way or waiting to be written are at most max_ranges + free_unwritten_ranges ranges.
	std::vector<ValueName> ranges_to_fetch(int max_ranges) const;
	// A range arrived: hands it to the storage. Ignores a range that is not missing or not of the object being
	// pulled.
	void write_range(const ValueName &range, std::vector<char> &&bytes, NodeStorage &storage);
	// The storage wrote a range. Once every range is written, the storage holds the object.
	void mark_range_written(const ValueName &range, NodeStorage &storage);

	// Memory budget: the ranges on their way or waiting to be written (ranges_to_fetch, with ranges_per_provider
	// ranges from each of Link::max_providers nodes), and one bit per range of the largest object, for which ranges
	// are written. A range costs its bytes and value_overhead_bytes, whether its pieces are still arriving or it
	// waits for the storage.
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
	// Whether the storage held the tables of the loaded shard's stage when the load started. If so, the compute
	// side reads table rows itself until the next load. Tables stored later are read through OnDemandValues, for
	// the node's own steps too, until the next load finds them.
	bool had_tables_at_load_ = false;
	std::optional<PullProgress> pull_progress_;
};

}  // namespace protocol
