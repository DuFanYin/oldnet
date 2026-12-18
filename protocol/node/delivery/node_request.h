// A request as a node has it (NodeRequest, Node::requests), in slices by layer: what its KV cache chain's rules see of it
// (KvCacheRequest, kv_cache_chain.h), what its computing's see (StepRequest, computing.h), and the whole, with how it is
// delivered, which getting there's rules read (here).
// Each of a request's things is a class whose state only its own methods write. A thing concludes from its own state,
// reading at most one or two of the request's things below it, those its concept is about, given as they are; and of
// the node, its facts (NodeContext). What follows from several of the request's things together is its layer's, a free
// function of that layer's slice (works_from, wanted). None sends, logs or counts: the core (Node) and the rules do that,
// in their order. What a conclusion reads is given to it, but where it is used: a fact that costs something to work out
// (how far the last stage is: PeerRecords::last_stage_progress) is worked out where a conclusion needs it, not before, for every caller.
#pragma once
#include "protocol/node/delivery/asked_peers.h"
#include "protocol/node/delivery/checkpoint_replication.h"
#include "protocol/node/step/computing.h"
#include "protocol/node/delivery/late_receivers.h"
#include "protocol/node/kv_cache/kv_cache_transfer.h"

namespace protocol {

// One request on this node (Node::requests): its KV cache chain's and its computing's slices (StepRequest), and how it is
// delivered: to whom it was pushed late, the nodes the wait asked and how far the asking went, the KV cache given to
// the nodes of its shard that asked and asked for, its checkpoints' copies to the storage locations off its shard.
struct NodeRequest : StepRequest {
	LateReceivers late;
	AskedPeers asked;
	KvCacheTransfer transfer;
	CheckpointReplication replication;
};

}	// namespace protocol
