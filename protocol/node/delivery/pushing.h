// Pushing (pushing.cpp): what this node makes, sent at once to the nodes that will need it (whom: targets; to a node
// that showed a push did not arrive, for a while: pushing to the late, LateReceivers), in pieces with their parity;
// the nodes promised a value told when it is made (fulfil_promises); where each value went (ValueStore::push_went,
// push_leaves); and, this node its shard's pushing node, its checkpoints' copies to the storage locations off the shard
// (push_copies). A rule: it holds no KV cache, reads and writes a request's things, and sends. The node hands it the
// values it made.
#pragma once
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "protocol/node/delivery/own_record.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"
#include "protocol/node/delivery/transport.h"

namespace protocol {

class Pushing {
public:
	Pushing(const NodeContext &node, const Link &link, NodeNetwork &net, NodeCounts &counts, Transport &transport,
		StoredCheckpoints &checkpoints, OwnRecord &own)
		: node(node), link(link), net(net), counts(counts), transport(transport), checkpoints(checkpoints), own(own)
	{
	}

	// a value's message and a token's, from this node; a value's header alone (its bytes are v's, sent in place)
	Msg value_msg(const NodeRequest &c, const ValueName &n, const Value &v) const;
	MsgHeader value_header(const NodeRequest &c, const ValueName &n, const Value &v) const;
	Msg token_msg(const NodeRequest &c, int32_t step, const HeldToken &t) const;

	// whom this node pushes a value it made to (targets)
	struct Targets {
		bool here = false;	// as a pushing node, to the takers of its own rack
		bool to_late_alone = true;	// to the late alone (Pushing to the late)
		bool all = false;	// to every taker it pushes to as a pushing node; to the late, to every one
		std::vector<int> to;
		bool none() const { return !all && to.empty(); }
	};
	Targets targets(const NodeRequest &c, const ValueName &n, const std::vector<int> &takers);

	// what it made, pushed; the nodes promised it told
	void push(NodeRequest &c, const ValueName &n, const Value &v);
	void push_slices(NodeRequest &c, uint32_t allreduce, int32_t step);
	// this node's partial sum of all-reduce `allreduce` of step `step` made in slices (Computing::partial_out): each but
	// its own rank's pushed to the shard of its rank, and the nodes promised a slice told
	void slices_made(NodeRequest &c, uint32_t allreduce, int32_t step);
	void push_token(NodeRequest &c, int32_t step);
	void made_value(NodeRequest &c, const ValueName &n, const Value &v);
	void fulfil_promises(NodeRequest &c, const ValueName &n, const std::function<Msg()> &msg_of, bool fits,
			   const std::function<bool(int)> &pushed);

	// its parity: whether node x pushes value n to node y with it, if n is in pieces (one datagram has none)
	bool with_parity(const NodeRequest &c, const ValueName &n, int x, int y) const;

	// where a value it pushed went: the multicast that reaches node x; in flight to x; its push went to x
	std::optional<Destination> mc_of(int x) const;
	bool in_flight(const Value &v, int x) const;
	bool sent_to(const Value &v, int x) const;

	// Where: the pushing node's copies of its shard's checkpoints
	void push_copies(NodeRequest &c);
	// this node leaves its shard, and is no longer its pushing node: the copies in flight go on as answers to pulls, if
	// asked
	void shard_left(NodeRequest &c);
	void push_copy(const NodeRequest &c, const ValueName &n, int x, const std::vector<char> &data);

private:
	void push_to_shard(NodeRequest &c, const ValueName &n, const Value &v, int q);
	void push_to_stage(NodeRequest &c, const ValueName &n, const Value &v, int s);
	bool near_and_away(int x, int q, int g, std::vector<int> &away) const;
	PieceRun pushed_run(const NodeRequest &c, const ValueName &n, const MsgHeader &h, const std::vector<char> &data, int y,
			    std::vector<char> &parity) const;
	void count_push(bool to_late_alone, size_t bytes);

	const NodeContext &node;
	const Link &link;
	NodeNetwork &net;		// a push to a stage, multicast
	NodeCounts &counts;
	Transport &transport;
	StoredCheckpoints &checkpoints;
	OwnRecord &own;			// a record to say no with (next_record)
};

}	// namespace protocol
