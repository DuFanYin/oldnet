// The most memory the protocol may use on a node, item by item. Each unit states its own bound next to what it keeps,
// and here they are added up. The planning supplies the model's numbers and reckons with the result
// (planning/budget.h).
#pragma once
#include <cstdint>

#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "protocol/serving/lane.h"
#include "protocol/serving/run_values.h"

namespace protocol {

struct MemoryBudget {
	// The values of the request it computes (max_run_values).
	RunValuesBudget run_values;
	// What it produces and reads for other nodes, and what waits for its uplink. The uplink's part is counted for
	// this many askers at once: one for each other shard of its own stage, one for each shard of the next stage,
	// and one that pulls weights.
	uint64_t for_peers = 0;
	// Its tables: what it knows of the other nodes, what it asks for, which asks it keeps, which pieces it sent,
	// and the request headers. Some grow with the number of nodes.
	uint64_t bookkeeping = 0;
	// On its way into its storage: the ranges it pulls, arriving or not yet written, and the snapshot it saved.
	uint64_t to_storage = 0;
};

// tokens: the most in one step. bytes_per_token: for each kind of value.
MemoryBudget max_memory_bytes(const Layout &layout, const GroupConfig &group_config, const Timing &timing, int tokens,
	const BytesPerToken &bytes_per_token);

}  // namespace protocol
