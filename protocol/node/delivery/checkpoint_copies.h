// A checkpoint's copies to the storage locations off its shard (CheckpointCopies, checkpoint_copies.cpp; docs/protocol.md,
// "Checkpoints": Where): the integrated model's Save to another node's storage, so that a whole copy is out of the shard
// as soon as its links allow, the shard's nodes sharing the locations (share). A rule: it holds no KV cache, reads and writes a request's things (its CheckpointReplication),
// and sends. The loop hands it each checkpoint taken here, and calls it each tick and whenever the link is free.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/node/delivery/node_request.h"
#include "protocol/node/delivery/transport.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"

namespace protocol {

class CheckpointCopies {
public:
	CheckpointCopies(const NodeContext &node, NodeCounts &counts, Transport &transport, StoredCheckpoints &checkpoints)
		: node(node), counts(counts), transport(transport), checkpoints(checkpoints)
	{
	}

	// the copies due of this node's shard's checkpoints
	void send(NodeRequest &c);
	// one copy of checkpoint n to storage location x, its bytes here or read again
	void send_one(const NodeRequest &c, const ValueName &n, int x, const std::vector<char> &data);
	// A checkpoint taken here (n): its bytes held on the link up for its copies before the storage takes them, if this node
	// sends some (true: its share is not empty); once saved, its copies begun (the bytes read again when its turn comes, if no copy of it is in
	// flight)
	bool hold(const NodeRequest &c, const ValueName &n, const std::vector<char> &data);
	void saved(NodeRequest &c, const ValueName &n);
	// this node leaves its shard: no copy is its any more; those in flight go on as answers to pulls, if asked
	void shard_left(NodeRequest &c);

private:
	// the storage locations off this node's shard it sends the copies to (checkpoint_copies.cpp)
	std::vector<int> share() const;

	const NodeContext &node;
	NodeCounts &counts;
	Transport &transport;
	StoredCheckpoints &checkpoints;
};

}	// namespace protocol
