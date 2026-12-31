// What this node asks other nodes for, by value name: the weights and tables its storage pulls, the requests and tokens
// its headers lack, and the inputs the lane's run lacks.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include "protocol/base/change_list.h"
#include "protocol/base/env.h"
#include "protocol/base/names.h"
#include "protocol/exchange/fetch_table.h"
#include "protocol/membership/peer_records.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/lane.h"
#include "protocol/serving/on_demand_values.h"
#include "protocol/serving/request_headers.h"
#include "protocol/serving/run_inputs.h"

namespace protocol {

// ---- the weights and the tables the storage pulls (HostedShard)
// The ranges to fetch and their priority: the first copy of the weights of this node's shard
// (ShardPeers::should_pull_first_copy) at Priority::step, because the shard waits for it, everything else as an extra
// copy. An extra copy starts no new range while the node lacks something more urgent, because its provider cannot
// make it yield on this node's downlink.
struct WeightsToFetch {
	std::vector<MissingValue> missing_values;
	// How many provider slots the first copy takes (0: there is none to pull). The log backfill gets the others
	// (find_log_backfill). A slot is counted while a range is still to come for it, even if the storage is behind
	// and none is asked for at the moment: otherwise the backfill would start a step in that moment and drop it
	// soon after, over and over.
	int slot_count = 0;
};
inline Priority pull_priority(const HostedShard &hosted_shard, bool should_pull_first_copy)
{
	const bool is_first_copy = should_pull_first_copy && hosted_shard.is_pulling_own_shard();
	return is_first_copy ? Priority::step : Priority::extra_copy;
}
// fetch_table: the ranges it is already fetching go on even if lacks_more_urgent. provider_count: how many nodes to
// pull from at once, StoredObjects::ranges_per_provider ranges from each. priority: pull_priority.
WeightsToFetch find_weights_to_fetch(const HostedShard &hosted_shard, const FetchTable &fetch_table, int provider_count,
	Priority priority, bool lacks_more_urgent);

// ---- what the storage pulls behind them (Snapshots)
// priority: of the pull, and of each of its values. There may be no value for now though the pull goes on: those that
// came are still to be written.
struct MoreForStorage {
	std::vector<MissingValue> missing_values;
	Priority priority = Priority::extra_copy;
};

// ---- what the stored headers lack: requests and their tokens
// They are asked for as the values that a step waits for: a node without the request itself computes none of its
// steps, and whether a header has every token decides whether other nodes compute the request again. A token that a
// step of the run waits for is fetched for the run.
constexpr int max_header_names = 32;  // as many as fit in a datagram behind the largest header (max_header_bytes)
// An endpoint, a node or a requester, that said it has more of a request than this node's header.
struct HeaderSource {
	int32_t endpoint = no_node;
	RequestReport report;
};
// For each requester, the endpoint that last reported more of its request than the header has. The latest report
// counts: the endpoint of an earlier one may have failed since.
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

// What to fetch for the headers: the request itself and, once that is stored, its tokens in order from the first
// missing one. Each is asked only from the endpoint that reported it, and not while that endpoint cannot be asked
// (PeerRecords::can_be_asked). Values the run is fetching are left out (run_table; nullptr: there is no run).
std::vector<MissingValue> find_header_values_to_fetch(const PeerRecords &peer_records, const RequestHeaders &headers,
	const std::map<int32_t, HeaderSource> &sources, const FetchTable *run_table, Time now);

// ---- memory budget: the most values fetched at once, for each local place
// max_header_names limits the tokens alone: the headers may lack the request itself of every requester besides.
inline uint64_t max_weights_names(const GroupConfig &group_config)
{
	return static_cast<uint64_t>(group_config.link.max_providers()) * StoredObjects::ranges_per_provider;
}
inline uint64_t max_request_names(const GroupConfig &group_config)
{
	return max_header_names + static_cast<uint64_t>(group_config.max_requesters);
}
// For the lane's run, on the stage that fetches the most. tokens: the most tokens in one step. Counted are:
// - the step being computed: its handoff, its stage's all-reduces, the head with what its shard gathers;
// - each of the fetch_ahead_steps steps after it: its handoff, its input and its table rows;
// - the inputs of on-demand values;
// - the request itself, and the log backfill: Link::max_providers steps, of each the input and the sums.
uint64_t max_run_names(const Layout &layout, const GroupConfig &group_config, int tokens);

// ---- what the lane's run needs
// What the run's missing values are derived from.
struct RunContext {
	const RequestRun &run;
	const HostedShard &hosted_shard;
	const OnDemandValues &on_demand_values;
	int32_t request_holder;  // Holders::request_holder
};
// The key of the run's missing values: while it is the same, they change only with what is held
// (ChangeList::held_changed).
struct MissingValuesKey {
	RunInputsKey inputs_key;
	int32_t request_holder = no_node;  // set only while the request itself is missing
	uint64_t on_demand_version = 0;
	// It changes when the storage gets a stage's tables, whose rows are read there from then on, not fetched.
	uint64_t storage_version = 0;
	// Whether table rows are read from the node's own storage was settled when the shard was loaded.
	uint32_t load_epoch = 0;
	std::vector<ValueName> log_backfill;  // from find_log_backfill
	Priority backfill_priority = Priority::background;
	bool operator==(const MissingValuesKey &) const = default;
};
// The values to fetch for this stage's log (spec: BackfillLog), of as many steps at once as there are provider slots
// left by the weights. max_log_step: Holders::max_stage_log_step. weights_slot_count: WeightsToFetch::slot_count.
// is_holding_up: CatchUp::is_holding_up.
inline std::vector<ValueName> find_log_backfill(
	const Env &env, const RequestRun &run, int32_t max_log_step, int weights_slot_count, bool is_holding_up)
{
	return run.log_values_to_fetch(max_log_step, env.max_providers() - weights_slot_count, is_holding_up);
}
MissingValuesKey make_missing_values_key(
	const RunContext &run_context, const std::vector<ValueName> &log_backfill, Priority backfill_priority);
// The run's missing inputs in the order they are fetched: what it needs to go on (list_run_inputs), then the log
// backfill, which blocks no step of its own. backfill_priority: Priority::step if the request waits for this node to
// catch up (CatchUp::is_holding_up), else background. At Priority::step the backfill comes first: the steps the logs
// have are what the request waits for, the earliest first, and a value of the next step among them is fetched like the
// others, from the nodes that hold it.
std::vector<RunInput> list_inputs_with_backfill(const RequestRun &run, const HostedShard &hosted_shard,
	const std::vector<ValueName> &log_backfill, Priority backfill_priority);
// The run's missing values, computed from scratch. Each value once, at the first input that needs it.
std::vector<MissingValue> find_missing_values(const RunContext &run_context, const std::vector<RunInput> &inputs);
// values_for_input: the values to ask for one missing input. It is empty for an all-reduce; find_missing_at has those.
// depends_on_value: whether they may change when `name` comes to be held or is dropped. It must cover every value that
// values_for_input and find_missing_at look up.
std::vector<MissingValue> values_for_input(const RunContext &run_context, const RunInput &run_input);
bool depends_on_value(const Env &env, const RunInput &run_input, const ValueName &name);
// The value missing at one position of an all-reduce (AllreduceState::size): a partial sum, the sum, or one of its
// other slices (nullopt: that one is not missing).
std::optional<MissingValue> find_missing_at(const AllreduceState &state, size_t position, BlockedSince blocked_since);

// The run's missing values, kept from one reconcile to the next in the run's FetchTable, one group per missing input.
// When the key changes (MissingValuesKey), the inputs are laid out again. Otherwise only what a changed value affects
// is updated: an all-reduce place by place (AllreduceState), any other input as a whole.
class RunInputTable {
public:
	// Updates the FetchTable where something changed. After that it matches find_missing_values(). new_inputs: the
	// inputs laid out again, which are moved from (nullptr: they are unchanged). changes: what changed since the
	// last call.
	void update(const RunContext &run_context, std::vector<RunInput> *new_inputs, const ChangeList &changes,
		FetchTable &fetch_table);

private:
	struct InputEntry {
		RunInput input;
		std::optional<AllreduceState> allreduce;  // set if the input is an all-reduce
		bool is_new = false;  // its state was computed in this update, so it has the changes already
	};

	// Takes over the inputs. An all-reduce that was there before keeps its state.
	void rebuild(const RunContext &run_context, std::vector<RunInput> &new_inputs);
	// Applies the changed values to the all-reduce of this group and sets the places they affect. is_all: sets
	// every place.
	void update_allreduce(const RunContext &run_context, size_t group, bool is_all, const ChangeList &changes,
		FetchTable &fetch_table);

	std::vector<InputEntry> inputs_;
};

}  // namespace protocol
