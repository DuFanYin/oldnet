// The memory budget: the most memory the protocol may use on a node, item by item. Each unit states its own bound next
// to what it keeps, and here they are added up. The budget follows from the layout, the group config, the timing, the
// most tokens in a step and the bytes per token of each kind of value. The planning supplies the model's numbers
// (planning/budget.h).
#pragma once
#include <cstdint>

#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "protocol/serving/lane.h"
#include "protocol/serving/run_values.h"

namespace protocol {

struct MemoryBudget {
	// The request's values: held whole, in flight, and not yet written (max_run_values).
	RunValuesBudget run_values;
	// What it holds for other nodes: what it makes on demand (OnDemandValues::max_memory_bytes), what it reads from
	// its storage, table rows included (LocalValues::max_read_bytes), and what waits for its uplink
	// (Uplink::max_queue_bytes_per_asker). The uplink's part is counted for 2 * P + 1 askers at once: one for each
	// shard of its own stage and of the next stage, and one that pulls weights.
	uint64_t for_peers = 0;
	// Its tables. Some grow with the number of nodes: what it heard of each (Membership), where each is
	// (Placement), how far each one's log is (PeerLogProgress), and which requester it last reported on to each
	// (RequestReporter). The others: what it asks for (Fetcher, KeptAskFetcher, ProviderSlots), the asks it keeps
	// for others (KeptAskTable, KeptAskProvider), the pieces it sent (Uplink::max_sent_record_bytes), and the
	// request headers (RequestHeaders).
	uint64_t bookkeeping = 0;
	// What it pulls into its storage: the ranges on their way and those not yet written
	// (HostedShard::max_memory_bytes). It takes as much while its shard's weights load as while it computes.
	uint64_t pulled_ranges = 0;
};

// tokens: the most in one step. bytes_per_token: for each kind of value.
MemoryBudget max_memory_bytes(const Layout &layout, const GroupConfig &group_config, const Timing &timing, int tokens,
	const BytesPerToken &bytes_per_token);

}  // namespace protocol
