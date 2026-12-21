// Serving pulls (pull_serving.cpp): the answer to a pull, the value or the record that says why not (pull_msg); a
// promise to say when a value asked about is made (promise), kept once it is (fulfil_promises); a checkpoint asked for
// (BulkGiving::give_checkpoint); and KV cache transfer at the giver: a KV cache given to the nodes of the shard that asked
// (give_snapshot, give_kv_cache, say_kv_cache_in_flight). A pull of a value this node made is evidence for pushing
// (Pushes::pulled). A rule: it holds no KV cache, reads and writes a request's things, and sends, values in their messages
// (value_msgs.h). The node hands it the pulls and the asks for a KV cache that come, and each value it made, once pushed.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "protocol/node/delivery/give_queue.h"
#include "protocol/link.h"
#include "protocol/node/assignment/stored_shards.h"
#include "protocol/node/base/node_log.h"
#include "protocol/node/delivery/request_delivery.h"
#include "protocol/node/delivery/own_record.h"
#include "protocol/node/delivery/pushes.h"
#include "protocol/value_roles.h"
#include "protocol/node/delivery/transport.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"

namespace protocol {

// What this node gives in bulk, of no request's things (BulkGiving): a checkpoint asked for, read and given at the
// taker's pace behind what else this node sends; a range of a shard its storage holds, alike; and whether a checkpoint or
// a KV cache given to a node is in flight.
// In flight: a pull of a checkpoint this node holds goes later, in pieces as a value goes (pieces.h), at the taker's
// pace, behind what else this node sends; one already in flight to the node that pulls it is not sent again: the
// answer says it is coming (name_in_flight).
class BulkGiving {
public:
	BulkGiving(const NodeContext &node, const Link &link, NodeCounts &counts, Transport &transport, StoredCheckpoints &checkpoints,
		   StoredShards &shards)
		: node(node), link(link), counts(counts), transport(transport), checkpoints(checkpoints), shards(shards)
	{
	}

	// A checkpoint or a KV cache in flight to node x (g): being read for it, its datagrams waiting for this node's
	// link up, or not yet off it; when it will have left the link up, as it reckons now
	bool given_in_flight(const BulkId &g) const;
	uint64_t given_until(const BulkId &g) const;
	// A pull of checkpoint w.name of the request of h: false if not stored here. One given already (its bytes on the
	// link up) or being read joined at once, any other waiting its turn (GiveQueue) behind those before it, as many held
	// to give at once as it may (checkpoints_given_most): queued_until, when it is in flight from, about (0: not waiting)
	bool give_checkpoint(const MsgHeader &h, const PullItem &w, const ReturnPath &from, bool *waiting = nullptr, uint64_t *queued_until = nullptr);
	// What node asker.src wants of checkpoint X(q, step) of the request of h, its bytes `data` (read, or still on the
	// link up), the way its pull came (asker.via)
	void answer_checkpoint(const MsgHeader &h, int32_t q, int32_t step, const ReturnPath &asker, const std::vector<char> &data,
			       const PullItem &w, bool *waiting = nullptr);
	// Checkpoint n of request c, read from the storage (its bytes `data`) for the nodes that pulled it meanwhile (to):
	// what each wants of it, the way its pull came
	void checkpoint_read(const NodeRequest &c, const ValueName &n, const std::vector<char> &data,
			     const std::map<ReturnPath, std::vector<PullItem>> &to);

	// A pull of range W(q, r) of a shard (of no request; ShardPulling at the taker, by piece from the first): the pieces
	// asked given, the way the pull came, if this node's storage holds the shard (its bytes still held on the link up, or
	// read: shard_range_read); one not given or read already waits its turn (GiveQueue) behind those before it, as many
	// given at once as it may (shard_ranges_in_turn: what one taker asks of it fills its link up; what it holds for them
	// the same whoever asks), the taker told about how long (NotGiven, queued); the shard not stored here, word of that
	void give_shard_range(const PullItem &w, const ReturnPath &from);
	void shard_range_read(const ValueName &n, const std::vector<char> &data, const std::map<ReturnPath, std::vector<PullItem>> &to) const;
	void shard_range_none(const ValueName &n, const ReturnPath &asker, int32_t why, uint32_t wait_ms = 0) const;
	// the asks waiting their turn given, as many as there is room for now (at the start of each event of the node's
	// (Node::Event), as what was given before leaves the link up)
	void give_waiting();

private:
	void answer_shard_range(const ValueName &n, const ReturnPath &asker, const std::vector<char> &data, const PullItem &w) const;
	void serve_checkpoint(const MsgHeader &h, const PullItem &w, const ReturnPath &from, bool *waiting = nullptr);
	void serve_range(const ValueName &n, const PullItem &w, const ReturnPath &from);
	bool checkpoint_room(uint32_t request_id, const ValueName &n) const;
	bool range_room(int q, int r) const;
	uint64_t turn_at(size_t ahead, uint64_t bytes) const;
	struct CheckpointAsk {
		MsgHeader h;
		PullItem w;
	};
	GiveQueue<PullItem> ranges_waiting;
	GiveQueue<CheckpointAsk> checkpoints_waiting;
	uint64_t last_checkpoint_bytes = 0;	// the last checkpoint given: how long one takes on the link up, about

	const NodeContext &node;
	const Link &link;
	NodeCounts &counts;
	Transport &transport;
	StoredCheckpoints &checkpoints;
	StoredShards &shards;
};

// What serving pulls uses of the node (the node holds one, and each PullServing is made of it and a request)
struct PullServingParts {
	const NodeContext &node;
	const Link &link;
	NodeCounts &counts;
	Transport &transport;
	OwnRecord &own;			// a record to say no with (next_record)
	Pushes &pushes;			// a pull of a value this node made: evidence that its pushes miss the node (pulled)
	BulkGiving &giving;		// a checkpoint given, and whether one is in flight
	const AllreduceForms &forms;	// an all-reduce's bytes: a slice cut from a sum held whole (Computing's)
};

// Serving the pulls of one request (made where it is used, of the node's part and the request): it reads the request
// (NodeRequest), and writes the partial sums of the head a node asked for (HeadDemands, the request's evidence), the
// promises (Promises), where its values went (Sent), and the KV cache given and who asked for it (KvCacheTransfer).
class PullServing : private PullServingParts {
public:
	PullServing(const PullServingParts &p, RequestDelivery &d)
		: PullServingParts(p), c(d.request), head_demands(d.request.heard.head_demands), promised(d.promised), sent(d.sent),
		  transfer(d.transfer)
	{
	}

	void pull_msg(const Msg &m, const ReturnPath &from);
	// made here and pushed, the nodes promised it told: a value (each slice of a partial sum in slices); the token of
	// step `step` (pushed: the nodes it was pushed to)
	void fulfil_promises(const ValueName &n);
	void fulfil_token_promises(int32_t step, const std::vector<int> &pushed);

	// KV cache transfer, at the giver: a node of its shard asks for its KV cache (MsgKind::kv_cache_ask). True: the
	// snapshot to give is to be begun now (KvCacheChain::snapshot_begins, the loop's)
	bool kv_cache_ask_msg(const Msg &m, const ReturnPath &from);
	void give_snapshot(std::vector<char> &&packed);

private:
	// the answer to one pull as it is made: the way the pull came (from) and the node or coordinator that pulled (src),
	// how long it says it has waited (waited, ms; -1: not said), and the record that says no to what it is not given
	// (nots), with until when what is said to be in flight will have left this node's link up (until: name_in_flight);
	// sums: the all-reduces' sums given for partial sums pulled, each once
	struct PullAnswer {
		const ReturnPath &from;
		int src;
		int32_t waited;
		std::vector<ValueName> nots;
		std::set<ValueName> sums;
		uint64_t until;
	};
	void answer_item(const PullItem &w, PullAnswer &a);
	bool answer_bulk(const PullItem &w, PullAnswer &a);
	bool answer_held(const PullItem &w, PullAnswer &a);
	void promise(const ValueName &n, int src, bool ask);
	// value n made (msg_of: its message, fits: in a datagram; pushed: whether this node's push went to a node)
	void tell_promised(const ValueName &n, const std::function<Msg()> &msg_of, bool fits, const std::function<bool(int)> &pushed);
	void give_value(const PullItem &w, const ValueName &vn, const Value &v, bool made_here, PullAnswer &a);
	// slice n of a sum this node holds whole, cut from it (none: it holds none, or its bytes are not known)
	std::optional<Value> cut_slice(const ValueName &n) const;
	void answer(const PullAnswer &a, Msg &&m);
	void say_not(const PullAnswer &a);
	Msg request_msg() const;
	bool give_kv_cache(const PullItem &w, const ReturnPath &from, bool *waiting = nullptr);
	void say_kv_cache_in_flight(const ReturnPath &asker, const ValueName &n);

	const NodeRequest &c;
	HeadDemands &head_demands;
	Promises &promised;
	Sent &sent;
	KvCacheTransfer &transfer;
};

}	// namespace protocol
