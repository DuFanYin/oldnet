// Pulling what is of a whole state's size (bulk_pulling.cpp): a checkpoint (Get) or the whole state of a node of the
// same shard (state transfer, at the taker), from the nodes that hold one, one copy (docs/protocol.md, "Where a shard's
// state comes from"). Its holders are asked one at a time in the one order, one more each time none asked before is
// waited for (ask_holders); its pieces are asked a window at a time at this node's pace, its link down (down; "On its
// way": the taker's side), those asked and not come taken for lost by what came since and how long that node's answers
// take; a checkpoint at a dead end is remembered (checkpoint_dead_found); a whole state is asked while the node holds
// none it can go on with, or a hint says its own is behind (ask_state).
// A rule: it holds no state. What it knows is the request's things' (IncomingValues, ValueWait, AskedPeers,
// StateRecovery) and the node's facts (node); it concludes across them and sends. The core hands it each tick and each
// piece that came, with the node's requests (what comes to the node in pieces comes at the node's pace, whatever its
// request); Pulling asks it whom a checkpoint waited for is asked of.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <vector>

#include "protocol/link.h"
#include "protocol/node/node_log.h"
#include "protocol/node/node_request.h"
#include "protocol/node/stored_checkpoints.h"
#include "protocol/node/transport.h"

namespace protocol {

class BulkPulling {
public:
	BulkPulling(const NodeFacts &node, const Link &link, NodeCounts &counts, NodeLog &log, Transport &transport,
		    StoredCheckpoints &checkpoints, Downlink &down)
		: node(node), link(link), counts(counts), log(log), transport(transport), checkpoints(checkpoints), down(down)
	{
	}

	// whom to ask for what several nodes hold, one copy
	struct Holders {
		std::vector<int> ask;
		int added = -1;	// of them, the one asked for the first time (-1: none)
	};
	Holders ask_holders(const NodeRequest &c, std::vector<int> can, uint64_t key, const std::function<int(int)> &has,
			    const std::set<int> &tried, bool enough, const std::function<bool(int)> &again) const;
	// Get: whom checkpoint n, waited for, is asked of now; it is at a dead end
	std::vector<int> checkpoint_asked(NodeRequest &c, const ValueName &n);
	void checkpoint_dead_found(NodeRequest &c, const ValueName &n);

	// On its way, at the taker, of the node's requests: a piece came from src (a trip timed: trip, 0 none); the rest
	// asked, a window at a time; each tick, what goes and what is taken for lost of each (review_pieces), then the rest
	// asked
	void piece_came(int src, uint64_t trip, std::map<uint32_t, NodeRequest> &requests);
	void ask_pieces(std::map<uint32_t, NodeRequest> &requests);
	void review_pieces(NodeRequest &c, const ValueName &n);
	void tick(std::map<uint32_t, NodeRequest> &requests);

	// A whole state asked of the nodes of its shard (state transfer), every tick: false when the node holds no state and
	// pulls no checkpoint to start from (nothing more is done for the request at this tick)
	bool ask_state(NodeRequest &c);

private:
	std::vector<int> state_asked(NodeRequest &c);
	bool behind(const NodeRequest &c) const;

	const NodeFacts &node;
	const Link &link;
	NodeCounts &counts;
	NodeLog &log;
	Transport &transport;
	StoredCheckpoints &checkpoints;	// what of a checkpoint coming it keeps (bulk_class), the one it pulls to take
	Downlink &down;			// this node's link down: the pace of what it pulls in bulk
};

}	// namespace protocol
