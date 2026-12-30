#include "protocol/node/memory.h"

#include <numeric>

#include "protocol/exchange/fetcher.h"
#include "protocol/exchange/kept_ask_table.h"
#include "protocol/exchange/local_values.h"
#include "protocol/exchange/peer_log_progress.h"
#include "protocol/exchange/provider_slots.h"
#include "protocol/membership/membership.h"
#include "protocol/membership/placement.h"
#include "protocol/optimize/kept_asks.h"
#include "protocol/optimize/snapshots.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/on_demand_values.h"
#include "protocol/serving/request_headers.h"
#include "protocol/serving/request_reporter.h"
#include "protocol/serving/stored_objects.h"
#include "protocol/transport/uplink.h"

namespace protocol {

MemoryBudget max_memory_bytes(const Layout &layout, const GroupConfig &group_config, const Timing &timing, int tokens,
	const BytesPerToken &bytes_per_token)
{
	MemoryBudget budget;
	budget.run_values = max_run_values(layout, group_config, tokens, bytes_per_token);

	// the other shards of its stage, the shards of the next stage, and one node that pulls weights
	const uint64_t own_stage_askers = static_cast<uint64_t>(layout.P) - 1,
		       next_stage_askers = static_cast<uint64_t>(layout.P), weights_askers = 1;
	const uint64_t askers = own_stage_askers + next_stage_askers + weights_askers;
	budget.for_peers = OnDemandValues::max_memory_bytes(layout);
	budget.for_peers +=
		askers * Uplink::max_queue_bytes_per_asker(timing, group_config.link, KeptAskTable::names_per_asker);
	budget.for_peers +=
		LocalValues::max_read_bytes(group_config.range_bytes, max_step_value_bytes(group_config.model, tokens));

	budget.bookkeeping = layout.memory_bytes();
	budget.bookkeeping += Membership::max_memory_bytes(layout, group_config);
	budget.bookkeeping += Placement::expected_memory_bytes(layout);
	budget.bookkeeping += PeerLogProgress::max_memory_bytes(layout.G, layout.N);
	budget.bookkeeping += RequestReporter::max_memory_bytes(layout.N, group_config.max_requesters);
	const uint64_t snapshot_names = Snapshots::max_fetched_names(group_config);
	budget.bookkeeping += Fetcher::max_memory_bytes(layout, group_config, tokens, snapshot_names);
	const uint64_t asked_names = Fetcher::max_asked_names(layout, group_config, tokens, snapshot_names);
	budget.bookkeeping += KeptAskFetcher::max_memory_bytes(layout, asked_names);
	budget.bookkeeping += ProviderSlots::max_memory_bytes(group_config.link.max_providers(), asked_names);
	const ByPriority<size_t> max_stored_counts =
		KeptAskTable::max_counts_for_uplink(group_config.link, timing.retry_interval(group_config.link));
	const size_t max_stored =
		std::accumulate(max_stored_counts.items.begin(), max_stored_counts.items.end(), size_t{ 0 });
	budget.bookkeeping += all_local_places.size() * KeptAskTable::max_memory_bytes(max_stored);
	// Each read that waits is for a kept ask.
	budget.bookkeeping += ReadsForPeers::max_queued_bytes(all_local_places.size() * max_stored);
	budget.bookkeeping += KeptAskProvider::max_memory_bytes(layout, group_config);
	budget.bookkeeping += Uplink::max_sent_record_bytes(timing, group_config.link);
	budget.bookkeeping += RequestHeaders::max_memory_bytes(group_config.n_ctx, group_config.max_requesters);
	// One more than are kept: a snapshot is dropped once two later ones are whole. Of one request: the group
	// computes a single stream, so one request at a time is unfinished, and the snapshots of any other are dropped.
	constexpr uint64_t snapshots_per_shard = Snapshots::kept_count + 1;
	static_assert(StoredObjects::snapshot_group_bytes(snapshots_per_shard) <=
		snapshots_per_shard * StoredObjects::entry_bytes);
	budget.bookkeeping +=
		StoredObjects::max_memory_bytes(layout, group_config.snapshot_every > 0 ? snapshots_per_shard : 0);

	budget.to_storage = HostedShard::max_memory_bytes(group_config);
	budget.to_storage += Snapshots::max_to_storage_bytes(
		group_config, static_cast<uint64_t>(tokens) * bytes_per_token.max_partial_sum);
	return budget;
}

}  // namespace protocol
