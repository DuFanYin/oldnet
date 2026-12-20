// A request at this node as delivery has it (RequestDelivery, Node::requests): the request itself (NodeRequest,
// request/node_request.h), and beside it what delivery keeps of it. The two live and go together: delivery
// keeps nothing of a request the node does not have. The loop holds them; each rule of delivery is made of the
// node's part of it and one request (Pulling(pulling_parts, d)), and takes from it, there alone, the request to read and
// the parts of delivery it writes; pushing finds a request by its id (Pushes). Each part is a class whose state
// only its own methods write; none sends, logs or counts: the loop and the rules do that, in their order.
#pragma once
#include "protocol/node/delivery/asked_peers.h"
#include "protocol/node/delivery/catching_up.h"
#include "protocol/node/delivery/checkpoint_replication.h"
#include "protocol/node/delivery/promises.h"
#include "protocol/node/delivery/receiving.h"
#include "protocol/node/delivery/sent.h"
#include "protocol/node/delivery/peer_arrivals.h"
#include "protocol/node/request/node_request.h"
#include "protocol/node/delivery/kv_cache_transfer.h"

namespace protocol {

// One request on this node (Node::requests): the request (NodeRequest), and how it is delivered: what of its values is
// coming and how each is pulled, the nodes promised each and where each went, the nodes the wait asked and how far the
// asking went, what came straight from the others (how far each has made, who asked for a KV cache), the KV cache given
// to the nodes of its shard that asked and asked for, its checkpoints' copies to the storage locations off its shard.
// What pushing holds of it is pushing's own (Pushing: to whom it pushes late, what the nodes said for pushing).
struct RequestDelivery {
	NodeRequest request;
	Receiving receiving;
	Promises promised;
	Sent sent;
	AskedPeers asked;
	PeerArrivals arrivals;
	KvCacheTransfer transfer;
	CheckpointReplication replication;
	CatchingUp catching;
};

}	// namespace protocol
