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
#include "protocol/node/delivery/request_delivery.h"
#include "protocol/node/delivery/pushes.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"
#include "protocol/node/delivery/transport.h"

namespace protocol {

// What pulling in bulk uses of the node (the node holds one, and each BulkPulling is made of it and a request)
struct BulkPullingParts {
	const NodeContext &node;
	NodeCounts &counts;
	Transport &transport;
	StoredCheckpoints &checkpoints;	// what of a checkpoint coming it keeps (bulk_class), the one it pulls to take
	Downlink &down;			// this node's link down: the pace of what it pulls in bulk
	const Pushes &pushes;		// whose link up is busy pushing: asked last
};

// Pulling a request's checkpoint or KV cache in bulk (made where it is used, of the node's part and the request): it
// reads the request (NodeRequest) and whom the wait asked (AskedPeers), and writes what comes in pieces (Receiving) and
// the KV cache asked for (KvCacheTransfer).
class BulkPulling : private BulkPullingParts {
public:
	BulkPulling(const BulkPullingParts &p, RequestDelivery &d)
		: BulkPullingParts(p), c(d.request), receiving(d.receiving), asked(d.asked), transfer(d.transfer)
	{
	}

	// The attempt's start: whom checkpoint n, waited for, is asked of now
	std::vector<int> checkpoint_asked(const ValueName &n);
	// In flight, at the taker: what goes and what is taken for missing of what comes in pieces, n
	void review_pieces(const ValueName &n);
	// A KV cache asked of the nodes of its shard (KV cache transfer), as the scheduler has it, every tick
	void ask_kv_cache();

private:
	// whom to ask for what several nodes hold, one copy
	struct Locations {
		std::vector<int> ask;
		int added = -1;	// of them, the one asked for the first time (-1: none)
	};
	Locations ask_locations(std::vector<int> can, uint64_t key, const std::function<int(int)> &has, const std::set<int> &tried,
				bool enough, const std::function<bool(int)> &again) const;
	std::vector<int> kv_cache_asked();

	const NodeRequest &c;
	Receiving &receiving;
	const AskedPeers &asked;
	KvCacheTransfer &transfer;
};

// In flight, at the taker: what is due of what comes in bulk from src (k): nothing; the pieces asked and not come taken for
// missing, and asked again (nothing came for missing_timeout_ms and as long as src's answer takes, once some came since the
// last ask; when nothing came since it, after ask_after_ms; not before the time src said they wait on its link up till);
// or src is gone (it has failed, or has sent nothing asked, nor said it waits, for failure_timeout_ms): what came of it goes
enum class BulkDue : uint8_t { none, missing, gone };
BulkDue bulk_due(const IncomingValue &k, int src, const NodeContext &node, const Downlink &down);

// What a piece that came tells the node's pace of what comes in bulk (Pulling::piece_in): nothing; a piece of a
// checkpoint or a KV cache came from src, timing a trip (trip: 0, none); one is whole, and its window is free
struct BulkPiece {
	enum class What : uint8_t { none, came, whole } what = What::none;
	int src = -1;
	uint64_t trip = 0;
};

// The pace of what comes to this node in bulk, of all its requests and the shard it pulls into its storage (BulkPacing):
// its link down, not its givers', sets it. A piece came (piece); each tick, what goes and what is taken for missing of
// each (BulkPulling::review_pieces; a shard's ranges: ShardPulling::tick); then the rest asked, a window at a time
// (ask_pieces).
class BulkPacing {
public:
	// ranges: what comes of the shard pulled into the storage (ShardPulling's)
	BulkPacing(const BulkPullingParts &bulk, const Link &link, Receiving &ranges) : bulk(bulk), link(link), ranges(ranges) {}

	void piece(const BulkPiece &p, std::map<uint32_t, RequestDelivery> &requests);
	void ask_pieces(std::map<uint32_t, RequestDelivery> &requests);
	void tick(std::map<uint32_t, RequestDelivery> &requests);

private:
	const BulkPullingParts &bulk;
	const Link &link;
	Receiving &ranges;
	size_t turn = 0;	// whose batch is asked next, of those of one kind (ask_pieces)
};

}	// namespace protocol
