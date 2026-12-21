// Pulling a shard's weights into this node's storage (ShardPulling; docs/protocol.md, "Shards"), when it is to load a
// shard its storage does not hold: its ranges (v_shard W(q, r)) of the nodes that hold the shard (Directory::shard_holders),
// as many at once as its link down takes (Link::bulk_holders), each range of one node, at this node's pace (BulkPacing:
// its link down's window, shared with what else comes in bulk), by piece from the first (its pieces known: no burst
// waited for). Of no request: it has a Receiving of its own. A rule over the shards' storage (StoredShards); the core
// hands it each tick and each MsgKind::shard that came, and the ranges written, and has its pieces asked after each.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/node/assignment/stored_shards.h"
#include "protocol/node/base/node_log.h"
#include "protocol/node/delivery/bulk_pulling.h"
#include "protocol/node/delivery/receiving.h"
#include "protocol/node/membership/node_context.h"

namespace protocol {

class ShardPulling {
public:
	ShardPulling(const NodeContext &node, const Link &link, NodeCounts &counts, NodeLog &log, StoredShards &stored,
		     const Downlink &down)
		: node(node), link(link), counts(counts), log(log), stored(stored), down(down)
	{
	}

	// shard q pulled from now (what came of another goes; its first ranges begun); pulled no more
	void begin(int q);
	void stop();
	int shard() const { return q; }
	int holder_of(int r) const	// the node range r comes from (-1: none, not begun or whole)
	{
		return r >= 0 && r < (int)ranges_.size() ? ranges_[(size_t)r].holder : -1;
	}
	Receiving &receiving() { return rcv; }	// what comes in pieces, paced with the requests' (BulkPacing)

	// A MsgKind::shard came: a piece of a range (whole: its bytes go to the storage, and the next ranges are begun), or a
	// holder's word that it gives none (it does not store the shard: not asked again; it gives as many as it may: asked
	// again a poll period later)
	BulkPiece piece_in(Msg &m, const ReturnPath &from);
	// Each tick: what is due of each range coming (bulk_due: what is missing asked again; of a holder gone, or silent
	// since its pieces were asked, the range asked of another), then ranges begun (begin_ranges)
	void tick();
	// range r of shard q written into the storage: true once every one is (the storage holds the shard: it loads now);
	// else the next ranges begun
	bool written(int q, int r);
	// none of the nodes that hold the shard has been alive and giving it for failure_timeout_ms: it cannot be pulled now
	bool failed() const;

private:
	struct Range {
		int holder = -1;	// asked of it, and not whole (-1: not asked)
	};
	struct Holder {
		int ranges = 0;		// ranges asked of it, not whole
		uint64_t again_at = 0;	// it gave none (busy): asked again then
		bool none = false;	// it does not hold the shard
	};
	ValueName name(int r) const { return ValueName{ v_shard, 0, q, r }; }
	// Ranges begun of the holders that can give them, in turn (shard_ranges_in_turn): two from each at most, the next once
	// every piece of those coming from it is asked, from at most bulk_holders() of them at once, the holders already
	// giving first; none while two wait to be written into the storage. As the pull begins, as a range is whole and as
	// one is written, not at the next tick: a holder's link up has the next range's pieces to send as the last of the one
	// before leave (Link::shard_range_bytes). What it holds of the shard is so a few ranges, whatever the shard's size
	void begin_ranges();
	void ask(int x, int r);	// range r begun of holder x: its pieces asked from the first (Receiving::expect)
	void drop(int r);	// range r comes no more of its holder: asked of another
	void take(int r, std::vector<char> &&data);
	bool asked_all(int x) const;	// every piece of the ranges coming from x has been asked of it

	const NodeContext &node;
	const Link &link;
	NodeCounts &counts;
	NodeLog &log;
	StoredShards &stored;
	const Downlink &down;
	int q = -1;
	uint64_t began = 0, no_holder_since = 0;
	std::vector<Range> ranges_;
	std::map<int, Holder> holders;
	std::set<int> gave;	// the holders that gave ranges of it
	Receiving rcv;
};

}	// namespace protocol
