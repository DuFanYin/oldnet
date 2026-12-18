// Where a request's KV cache comes from when this node has none (docs/protocol.md, "Where a shard's KV cache comes from":
// The attempt's start): the attempt's start (KvCacheSource). Which checkpoint the KV cache snapshots is the KV cache's
// (KvCacheState::snapshot_checkpoint); its copies to the storage locations (CheckpointReplication) and a KV cache given by a node of
// the shard (KvCacheTransfer) are getting there's. The
// checkpoints its storage holds are the node's (StoredCheckpoints), and those a recomputation may start from the
// coordinator's and the node's alike (CheckpointRetention); the KV cache chain puts them to work (kv_cache_chain.h).
// A request's things, as all of them are (node_request.h): each reads only what its methods are given, and sends, logs and
// counts nothing.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include "protocol/completed_checkpoint.h"
#include "protocol/msg.h"
#include "protocol/node/membership/node_context.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"
#include "protocol/settings.h"

namespace protocol {

// Where the request's KV cache comes from when this node has none (KvCacheSource; The attempt's start): the attempt's
// start, and the locations of its checkpoint its coordinator told it. Asking the nodes of its shard for a KV cache is
// getting there's (KvCacheTransfer).
class KvCacheSource {
public:
	// Locations: the locations of this shard's checkpoint the attempt starts from, as its coordinator told it (from the
	// latest poll of this attempt that told any)
	bool told_location(int x) const { return std::find(told_.begin(), told_.end(), x) != told_.end(); }

	// The attempt's start: where this node takes the request's KV cache from, with none (start_source, which reads the rest
	// of the request): its own checkpoint of the attempt's start (the empty KV cache among them), or that one it pulls
	// (no_step: it has a KV cache)
	struct Source {
		int32_t step = no_step;
		bool own = false;
	};
	// The locations: whom checkpoint n is pulled from, and who must have said it has not for a lost value: the nodes the
	// directory has on its shard and the layout's storage locations of it, and, of the attempt's start of this node's shard, those
	// its coordinator told it of
	std::vector<int> locations(const ValueName &n, const NodeContext &node, int32_t start) const;

	// a new attempt: nothing told of the locations in it
	void attempt_begins() { told_.clear(); }
	// a poll told these locations, of the N nodes
	void locations_told(const std::vector<int> &locations, int N);

private:
	std::vector<int> told_;
};

}	// namespace protocol
