// Serving pulls (pull_serving.cpp): the answer to a pull, the value or the record that says why not (pull_msg); a
// promise to say when a value asked about is made (promise), kept once it is (fulfil_promises); a checkpoint asked for
// (StoredCheckpoints::give); and KV cache transfer at the giver: a KV cache given to the nodes of the shard that asked
// (give_snapshot, give_kv_cache, say_kv_cache_in_flight). A pull of a value this node made is evidence for pushing
// (Pushes::pulled). A rule: it holds no KV cache, reads and writes a request's things, and sends, values in their messages
// (value_msgs.h). The node hands it the pulls and the asks for a KV cache that come, and each value it made, once pushed.
#pragma once
#include <cstdint>
#include <functional>
#include <set>
#include <vector>

#include "protocol/link.h"
#include "protocol/node/base/node_log.h"
#include "protocol/node/delivery/node_request.h"
#include "protocol/node/delivery/own_record.h"
#include "protocol/node/delivery/pushes.h"
#include "protocol/node/delivery/transport.h"
#include "protocol/node/kv_cache/kv_cache_chain.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"

namespace protocol {

class PullServing {
public:
	PullServing(const NodeContext &node, const Link &link, NodeCounts &counts, Transport &transport, StoredCheckpoints &checkpoints,
		    OwnRecord &own, KvCacheChain &chain, Pushes &pushes)
		: node(node), link(link), counts(counts), transport(transport), checkpoints(checkpoints), own(own), chain(chain),
		  pushes(pushes)
	{
	}

	void pull_msg(NodeRequest &c, const Msg &m, const ReturnPath &from);
	Msg request_msg(const NodeRequest &c) const;
	void promise(NodeRequest &c, const ValueName &n, int src, bool ask);
	// made here and pushed, the nodes promised it told: a value; the slices of this node's partial sum of all-reduce
	// `allreduce` of step `step`; the token of step `step` (pushed: the nodes it was pushed to)
	void fulfil_promises(NodeRequest &c, const ValueName &n);
	void fulfil_slice_promises(NodeRequest &c, uint32_t allreduce, int32_t step);
	void fulfil_token_promises(NodeRequest &c, int32_t step, const std::vector<int> &pushed);

	// KV cache transfer, at the giver: a node of its shard asks for its KV cache (MsgKind::kv_cache_ask)
	void kv_cache_ask_msg(NodeRequest &c, const Msg &m, const ReturnPath &from);
	void give_snapshot(NodeRequest &c, std::vector<char> &&packed);
	bool give_kv_cache(const NodeRequest &c, const PullItem &w, const ReturnPath &from, bool *waiting = nullptr);
	void say_kv_cache_in_flight(const NodeRequest &c, const ReturnPath &asker, const ValueName &n);

	// In flight: a pull of a checkpoint this node holds goes later, in pieces as a value goes (pieces.h), at the
	// taker's pace, behind what else this node sends; one already in flight to the node that pulls it is not sent
	// again: the answer says it is coming (name_in_flight).
	// A checkpoint or a KV cache in flight to node x (g): being read for it, its datagrams waiting for this node's
	// link up, or not yet off it; when it will have left the link up, as it reckons now
	bool given_in_flight(const BulkId &g) const;
	uint64_t given_until(const BulkId &g) const;
	bool give_checkpoint(const MsgHeader &h, const PullItem &w, const ReturnPath &from, bool *waiting = nullptr);
	// What node asker.src wants of checkpoint X(q, step) of the request of h, its bytes `data` (read, or still on the
	// link up), the way its pull came (asker.via)
	void answer_checkpoint(const MsgHeader &h, int32_t q, int32_t step, const ReturnPath &asker, const std::vector<char> &data,
			       const PullItem &w, bool *waiting = nullptr);

private:
	// the answer to one pull as it is made: the way the pull came (from) and the node or coordinator that pulled (src), how
	// long it says it has waited (waited, ms; -1: not said), and the record that says no to what it is not given (nots),
	// with until when what is said to be in flight will have left this node's link up (until: name_in_flight); sums: the
	// all-reduces' sums given for partial sums pulled, each once
	struct PullAnswer {
		const ReturnPath &from;
		int src;
		int32_t waited;
		std::vector<ValueName> nots;
		std::set<ValueName> sums;
		uint64_t until;
	};
	void answer_item(NodeRequest &c, const PullItem &w, PullAnswer &a);
	bool answer_bulk(NodeRequest &c, const PullItem &w, PullAnswer &a);
	bool answer_held(NodeRequest &c, const PullItem &w, PullAnswer &a);
	// value n made (msg_of: its message, fits: in a datagram; pushed: whether this node's push went to a node)
	void tell_promised(NodeRequest &c, const ValueName &n, const std::function<Msg()> &msg_of, bool fits,
			   const std::function<bool(int)> &pushed);
	void give_value(NodeRequest &c, const PullItem &w, const ValueName &vn, bool made_here, PullAnswer &a);
	void answer(const PullAnswer &a, Msg &&m, bool reliable);
	void say_not(const NodeRequest &c, const PullAnswer &a);

	const NodeContext &node;
	const Link &link;
	NodeCounts &counts;
	Transport &transport;
	StoredCheckpoints &checkpoints;
	OwnRecord &own;			// a record to say no with (next_record)
	KvCacheChain &chain;		// a snapshot begun for a KV cache asked for
	Pushes &pushes;			// a pull of a value this node made: evidence that its pushes miss the node (pulled)
};

}	// namespace protocol
