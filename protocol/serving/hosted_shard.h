// The shard a node serves: which shard it is on, which shard's weights the compute side has loaded, and which weights
// and tables it pulls into its storage (StoredObjects), one object at a time. It knows nothing of requests.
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
#include "protocol/serving/stored_objects.h"

namespace protocol {

class HostedShard {
public:
	HostedShard(const Env &env, StoredObjects &stored_objects)
		: env_(env),
		  stored_objects_(stored_objects)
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
	bool is_loading() const { return loading_shard_ != no_shard; }  // the current shard, or one that it has left
	// Whether to load the current shard's weights now: the storage holds them, and the compute side neither has
	// them nor is loading them. A load of a shard that the node has left is replaced.
	bool should_load() const;
	// Loads the current shard's weights, in a new load epoch. The caller checks should_load() first, and drops the
	// run's KV cache, which the compute side loses with a load.
	void start_load(ComputeSide &compute);
	// Whether the load under way is of a shard that the node has left for one that its storage does not hold. That
	// one is to be pulled, and nobody waits for the load.
	bool should_drop_load() const;
	void drop_load(ComputeSide &compute);
	// Takes the compute side's answer that a load is done. False: a later load has begun, and nothing changes.
	bool finish_load(uint32_t of_epoch);

	// ---- what the storage holds of weights and tables
	bool stores_weights(int32_t shard) const { return stored_objects_.holds(weights_name(shard, 0)); }
	bool stores_tables(int32_t stage) const { return stored_objects_.holds(tables_name(stage, 0)); }
	std::set<int32_t> stored_shards() const;  // the shards whose weights it holds
	std::set<int32_t> stored_tables() const;  // the stages whose tables it holds
	// Grows by one with each later change of these. Cached results use it as a key.
	uint64_t storage_version() const { return stored_objects_.weights_and_tables_version(); }
	// How the storage differs from what the layout assigns to this node.
	StorageDiff storage_diff() const
	{
		return env_.layout.make_storage_diff(env_.id, stored_shards(), stored_tables());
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
	const StoredObjects::PullProgress *pull_progress() const  // nullptr: it is pulling none of these
	{
		return pulled_object_ ? stored_objects_.find_pull(*pulled_object_) : nullptr;
	}
	std::vector<ValueName> ranges_to_fetch(int max_ranges) const
	{
		const StoredObjects::PullProgress *pull = pull_progress();
		return pull ? stored_objects_.ranges_to_fetch(*pull, max_ranges) : std::vector<ValueName>{};
	}
	bool is_pulling_own_shard() const;

	// Memory budget: the ranges of one object being pulled (StoredObjects::max_ranges_in_memory), and one bit per
	// range of the largest (StoredObjects::PullProgress::is_range_written).
	static uint64_t max_memory_bytes(const GroupConfig &group_config);

private:
	// The object to start pulling now (nullopt: none, or the current pull goes on).
	std::optional<ValueName> choose_object_to_pull() const;

	const Env &env_;
	StoredObjects &stored_objects_;
	int32_t current_shard_ = no_shard;
	int32_t loaded_shard_ = no_shard;
	int32_t loading_shard_ = no_shard;  // no_shard: no load is under way
	uint32_t load_epoch_ = 0;
	// The stage whose table rows the compute side reads itself: the loading shard's stage, if the storage held its
	// tables when the last load began (no_stage: it did not, or nothing was loaded yet).
	int32_t tables_stage_at_load_ = no_stage;
	std::optional<ValueName> pulled_object_;  // the one pulled last; its pull may be over (pull_progress)
};

}  // namespace protocol
