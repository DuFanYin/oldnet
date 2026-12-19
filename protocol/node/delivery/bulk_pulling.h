// Pulling what is of a KV cache's size (bulk_pulling.cpp): a checkpoint (The attempt's start) or the KV cache of a node of the
// same shard (KV cache transfer, at the taker), from the nodes that hold one, one copy (docs/protocol.md, "Where a shard's
// state comes from"). Its locations are asked one at a time (ask_locations); its pieces a window at a time at this node's
// pace (down); a KV cache while the node holds none it can progress with, or a node of its shard is farther on
// (ask_kv_cache). A rule: it holds no KV cache; the core hands it each tick and each piece that came.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <vector>

#include "protocol/link.h"
#include "protocol/node/base/node_log.h"
#include "protocol/node/delivery/node_request.h"
#include "protocol/node/delivery/pushes.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"
#include "protocol/node/delivery/transport.h"

namespace protocol {

class BulkPulling {
public:
	BulkPulling(const NodeContext &node, const Link &link, NodeCounts &counts, NodeLog &log, Transport &transport,
		    StoredCheckpoints &checkpoints, Downlink &down, const Pushes &pushes)
		: node(node), link(link), counts(counts), log(log), transport(transport), checkpoints(checkpoints), down(down),
		  pushes(pushes)
	{
	}

	// whom to ask for what several nodes hold, one copy
	struct Locations {
		std::vector<int> ask;
		int added = -1;	// of them, the one asked for the first time (-1: none)
	};
	Locations ask_locations(const NodeRequest &c, std::vector<int> can, uint64_t key, const std::function<int(int)> &has,
			    const std::set<int> &tried, bool enough, const std::function<bool(int)> &again) const;
	// The attempt's start: whom checkpoint n, waited for, is asked of now
	std::vector<int> checkpoint_asked(NodeRequest &c, const ValueName &n);

	// In flight, at the taker, of the node's requests: a piece came from src (a trip timed: trip, 0 none); the rest
	// asked, a window at a time; each tick, what goes and what is taken for missing of each (review_pieces), then the rest
	// asked
	void piece_came(int src, uint64_t trip, std::map<uint32_t, NodeRequest> &requests);
	void ask_pieces(std::map<uint32_t, NodeRequest> &requests);
	void review_pieces(NodeRequest &c, const ValueName &n);
	void tick(std::map<uint32_t, NodeRequest> &requests);

	// A KV cache asked of the nodes of its shard (KV cache transfer), every tick
	void ask_kv_cache(NodeRequest &c);

private:
	std::vector<int> kv_cache_asked(NodeRequest &c);

	const NodeContext &node;
	const Link &link;
	NodeCounts &counts;
	NodeLog &log;
	Transport &transport;
	StoredCheckpoints &checkpoints;	// what of a checkpoint coming it keeps (bulk_class), the one it pulls to take
	Downlink &down;			// this node's link down: the pace of what it pulls in bulk
	const Pushes &pushes;		// whose link up is busy pushing: asked last
};

}	// namespace protocol
