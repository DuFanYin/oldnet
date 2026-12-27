// What this node asks other nodes for, by value name: the weights and tables its storage pulls, the requests and tokens
// its headers lack, and the inputs the lane's run lacks. Which node is asked is decided in fetch_target.h, and how the
// pieces are fetched in fetch_table.h.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/names.h"
#include "protocol/exchange/fetch_table.h"
#include "protocol/membership/peer_records.h"
#include "protocol/membership/placement.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/lane.h"
#include "protocol/serving/on_demand_values.h"
#include "protocol/serving/request_headers.h"
#include "protocol/serving/run_inputs.h"

namespace protocol {

// ---- the weights and the tables the storage pulls (HostedShard)
// A shard's weights, or a stage's tables, are pulled from as many nodes at once as answer and say they store them
// (Holders::count_nodes_to_pull_from), up to Link::max_providers, and HostedShard::ranges_per_provider ranges from
// each. All of it is an extra copy, except the first copy of the weights of this node's shard
// (ShardPeers::should_pull_first_copy). An extra copy starts no new range while something more urgent is being fetched,
// because its provider cannot make it yield on this node's downlink.
struct WeightsToFetch {
	std::vector<MissingValue> missing_values;
	// How many provider slots the weights of this node's shard take (0: they are not being pulled, or only as an
	// extra copy). They come before the log backfill, and an extra copy comes after it. A slot stays reserved while
	// a range is still to come for it, even if none is asked for at the moment because the storage is behind.
	// Otherwise the log would start a step in that moment and drop what arrived of it soon after, over and over.
	int slot_count = 0;
};
// should_pull_first_copy: this node is to pull the first copy of its shard's weights.
inline bool is_pulling_extra_copy(const HostedShard &hosted_shard, bool should_pull_first_copy)
{
	return hosted_shard.pull_progress() && !(should_pull_first_copy && hosted_shard.is_pulling_own_shard());
}
// fetch_table: the ranges it is already fetching go on even if has_more_urgent_fetch. provider_count: how many nodes to
// pull from at once. has_more_urgent_fetch: something more urgent is being fetched.
WeightsToFetch find_weights_to_fetch(const HostedShard &hosted_shard, const FetchTable &fetch_table, int provider_count,
	bool should_pull_first_copy, bool has_more_urgent_fetch);

// ---- what the stored headers lack: requests and their tokens
// No step waits for these. A token that a step waits for is fetched for the run.
constexpr int max_header_names = 32;  // as many as one datagram asks for
// An endpoint, a node or a requester, that said it has more of a request than this node's header.
struct HeaderSource {
	int32_t endpoint = no_node;
	RequestReport report;
};
// For each requester, the endpoint that last reported more of its request than the header has. Updated at every report:
// the endpoint asked may fail while another one reports the same.
class HeaderSources {
public:
	void record_report(const RequestHeaders &headers, int32_t node, const RequestReport &report)
	{
		if (headers.is_behind(report))
			sources_[report.request.requester] = HeaderSource{ node, report };
	}
	// Drops the entries that the headers have caught up with.
	void drop_outdated(const RequestHeaders &headers)
	{
		std::erase_if(sources_, [&](const auto &m) { return !headers.is_behind(m.second.report); });
	}
	const std::map<int32_t, HeaderSource> &sources() const { return sources_; }  // by requester

private:
	std::map<int32_t, HeaderSource> sources_;
};

// What to fetch for the headers: the request itself, then its tokens in order from the first missing one. Each is asked
// only from the endpoint that reported it, and not while that endpoint does not answer. Values the run is fetching are
// left out (run_table; nullptr: there is no run).
std::vector<MissingValue> find_header_values_to_fetch(const PeerRecords &peer_records, const RequestHeaders &headers,
	const std::map<int32_t, HeaderSource> &sources, const FetchTable *run_table, uint64_t now);

// ---- memory budget: the most values fetched at once, for each local store
// For the weights and for the headers. The headers may fetch the request itself for each requester besides the tokens.
inline uint64_t max_weights_names(const GroupConfig &group_config)
{
	return (uint64_t)group_config.link.max_providers() * HostedShard::ranges_per_provider;
}
inline uint64_t max_request_names(const GroupConfig &group_config)
{
	return max_header_names + (uint64_t)group_config.max_requesters;
}
// For the lane's run, on the stage that fetches the most. tokens: the most tokens in one step. Counted are:
// - the step being computed: the handoff from the stage before, the head with the partial sums its shard gathers, and
//   one step's all-reduces of its own stage (those of the next step are fetched only once these have their sums). An
//   all-reduce takes at most 2 P values: the partial sums, the sum and its other slices;
// - each step fetched ahead: the handoff before, the step's input and its table rows;
// - the inputs of on-demand values: the last stage's output, for one node of each shard and each step ahead, and the
//   tokens of a step's table rows for each of those. Of neither more than a request has tokens;
// - the request itself, and the log backfill: Link::max_providers steps, of each the input and the sums.
uint64_t max_run_names(const Layout &layout, const GroupConfig &group_config, int tokens);

// ---- what the lane's run needs
// What the run's missing values are derived from.
struct RunContext {
	const Lane &lane;
	const HostedShard &hosted_shard;
	const OnDemandValues &on_demand_values;  // what the run makes for other nodes
	int32_t request_holder;                  // who has the request itself (Holders::request_holder)
};
// The key of the run's missing values: everything they depend on, except which values are held or arriving.
struct MissingValuesKey {
	RunInputsKey inputs_key;
	int32_t request_holder = no_node;  // set only while the request itself is missing
	uint64_t on_demand_version = 0, placement_version = 0;
	// It tells which stages' tables the storage holds. Their rows are read there, not fetched
	// (OnDemandValues::can_produce).
	uint64_t storage_version = 0;
	std::vector<ValueName> log_backfill;  // from find_log_backfill
	bool operator==(const MissingValuesKey &) const = default;
};
// The values to fetch for this stage's log (spec: BackfillLog). max_log_step: the last step that some node of the stage
// says its log has (max_stage_log_step; no_step: none). weights_slot_count: WeightsToFetch::slot_count. The backfill
// covers as many steps at once as there are provider slots left by the weights: both arrive over one downlink, and the
// log can wait, because filling and replaying a step is faster than computing it was.
inline std::vector<ValueName> find_log_backfill(
	const Env &env, const Lane &lane, int32_t max_log_step, int weights_slot_count)
{
	return lane.log_values_to_fetch(max_log_step, env.max_providers() - weights_slot_count);
}
// log_backfill: from find_log_backfill.
MissingValuesKey make_missing_values_key(
	const RunContext &run_context, const Placement &placement, const std::vector<ValueName> &log_backfill);
// The run's missing inputs in the order they are fetched: what it needs to go on, then the log backfill, which blocks
// nothing.
std::vector<RunInput> list_inputs_with_backfill(
	const Lane &lane, const HostedShard &hosted_shard, const std::vector<ValueName> &log_backfill);
// The run's missing values, computed from scratch. Each value once, at the first input that needs it.
std::vector<MissingValue> find_missing_values(const RunContext &run_context, const std::vector<RunInput> &inputs);
// values_for_input: the values to ask for one missing input. It is empty for an all-reduce; find_missing_at has those.
// depends_on_value: whether the values asked for this input may change when `name` is stored, is dropped, or starts or
// stops arriving.
std::vector<MissingValue> values_for_input(const RunContext &run_context, const RunInput &run_input);
bool depends_on_value(const Env &env, const RunInput &run_input, const ValueName &name);
// The value missing at one place of an all-reduce (AllreduceState::size): a partial sum, the sum, or one of its other
// slices. nullopt: that one is not missing.
std::optional<MissingValue> find_missing_at(const AllreduceState &state, size_t position, BlockedSince blocked_since);

// The run's missing values, kept from one reconcile to the next. The values are in the run's FetchTable, one group per
// missing input. When the key changes (MissingValuesKey), the inputs are laid out again. Otherwise only what a changed
// value affects is updated: an all-reduce place by place (AllreduceState), any other input as a whole.
class RunInputTable {
public:
	struct InputEntry {
		RunInput input;
		std::optional<AllreduceState> allreduce;  // set if the input is an all-reduce
		bool is_new = false;                      // just computed, and not in the FetchTable yet
	};
	const std::vector<InputEntry> &inputs() const { return inputs_; }
	// Updates the FetchTable where something changed. After that it matches find_missing_values(). new_inputs: the
	// inputs laid out again, which are moved from (nullptr: they are unchanged). changes: what changed since the
	// last call.
	void update(const RunContext &run_context, std::vector<RunInput> *new_inputs, const ChangeList &changes,
		FetchTable &fetch_table);

private:
	std::vector<InputEntry> inputs_;
	// Takes over the new inputs. An all-reduce that was there before keeps its state.
	void rebuild(const RunContext &run_context, std::vector<RunInput> &new_inputs);
	// Applies the changed values to the all-reduce of this group and sets the places they affect. is_all: sets
	// every place.
	void update_allreduce(const RunContext &run_context, size_t group, bool is_all, const ChangeList &changes,
		FetchTable &fetch_table);
};

}  // namespace protocol
