// What a lane's run is missing, by name, and since when each missing value has blocked it. Both are read from the run
// and from what the node holds. Which node a value is asked of is decided elsewhere (exchange/).
#pragma once
#include <cstdint>
#include <utility>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/names.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/lane.h"

namespace protocol {

// Since when a missing value has blocked the run.
// - first_asked: since it was first asked for.
// - compute_stopped: since the compute side stopped for it (KvCacheState::idle_since). The current step waits at this
//   all-reduce, or no step is being computed and this is an input of the next one.
// - not_blocking: it is asked for ahead of the step that takes it.
enum class BlockedSince : uint8_t { first_asked, compute_stopped, not_blocking };

// One thing that a lane's run is missing. list_run_inputs lists them in the order they are asked for. Until the request
// itself is here, that is the only one. After that: the inputs of the on-demand values; the all-reduces of the current
// step; and for each of the next steps its input, its all-reduces that are asked for ahead, and its table rows.
//
// Kind::log is a value that the stage's log lacks and another node's log holds. The caller knows the other nodes' logs
// and adds these at the end (Lane::log_values_to_fetch). They are asked of the stage's nodes.
struct RunInput {
	enum class Kind : uint8_t { request, on_demand_inputs, allreduce, value, log } kind = Kind::value;
	int32_t step = no_step;    // Kind::allreduce
	Allreduce allreduce = {};  // Kind::allreduce
	ValueName name = {};       // Kind::value, Kind::log
	BlockedSince blocked_since = BlockedSince::first_asked;
};

std::vector<RunInput> list_run_inputs(const Lane &lane, const HostedShard &hosted_shard);
// Whether the current step has the sum of every all-reduce of its own stage, the head's apart (false: there is no
// current step). Then the all-reduces of the next step are asked for.
bool has_all_stage_sums(const Lane &lane);
// What list_run_inputs depends on: while the key is the same, so is the list. Cached results use it as a key.
struct RunInputsKey {
	bool has_request = false;  // the request itself is in memory
	int32_t shard = no_shard;
	int32_t loaded_shard = no_shard;
	RequestId request_id = {};
	int32_t kv_cache_step = no_step;
	int32_t computing_step = no_step;  // no_step: none
	int waiting_allreduce = -1;        // the all-reduce the step waits at (-1: none)
	bool has_all_stage_sums = false;
	bool operator==(const RunInputsKey &) const = default;
};
RunInputsKey make_run_inputs_key(const Lane &lane, const HostedShard &hosted_shard);

// What is held and what is missing of an all-reduce that the run takes part in. The run needs the sum, or every partial
// sum. Each value has a position of its own, so a value that arrives is looked up alone, however many partial sums
// there are.
//
// In slices (Allreduce::is_sliced), `sum` is the slice of the sum that this shard's rank makes, `partial_sums` are that
// rank's slices of the other shards' partial sums, and `slices` are the other slices of the sum.
struct AllreduceState {
	struct AllreduceValue {
		ValueName name;
		bool is_held = false;
		bool operator==(const AllreduceValue &) const = default;
	};
	// The whole sum is held: nothing is missing, and the other fields are no longer kept up to date.
	bool is_done = false;
	AllreduceValue sum;
	// The other shards' partial sums. At the head's all-reduce, first those that this shard gathers to make its
	// own.
	std::vector<AllreduceValue> partial_sums;
	uint32_t gathered_count = 0;  // how many of them are gathered
	// This shard's own partial sum is held, so none of the gathered ones is missing.
	bool has_own_partial_sum = false;
	std::vector<AllreduceValue> slices;                            // in slices: the other slices of the sum
	std::vector<std::pair<int32_t, uint32_t>> positions_by_shard;  // positions in partial_sums, ascending by shard
	// The positions: first the partial sums, then the sum, then the slices.
	size_t sum_position() const { return partial_sums.size(); }
	size_t slice_position(size_t index) const { return sum_position() + 1 + index; }
	size_t size() const { return slice_position(slices.size()); }
	bool is_partial_sum_missing(size_t position) const
	{
		return !partial_sums[position].is_held && !(position < gathered_count && has_own_partial_sum);
	}
	bool operator==(const AllreduceState &) const = default;
};
// Computes the state from what the lane holds now.
AllreduceState make_allreduce_state(const Lane &lane, int32_t shard, const Allreduce &allreduce);
// The positions of an all-reduce at which a value may have become missing or stopped being missing.
struct AllreduceChange {
	bool is_all = false;  // every position: is_done has changed
	std::vector<size_t> positions;
};
// Updates the state after `name`, a value of this all-reduce, came to be held or was dropped. It is the whole sum, a
// slice of the sum, or a partial sum. If it is the whole sum, every slice may have changed, since slices are cut from
// it.
AllreduceChange update_allreduce_state(
	const Lane &lane, int32_t shard, const Allreduce &allreduce, AllreduceState &state, const ValueName &name);

}  // namespace protocol
