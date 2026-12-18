// Where a request's state comes from when this node has none (docs/protocol.md, "Checkpoints": Get): the attempt's start
// (StateRecovery). Which checkpoint the state saves is the state's (ShardState::save); its copies to the storers
// (CheckpointReplication) and a whole state given by a node of the shard (StateTransfer) are getting there's. The
// checkpoints its storage holds are the node's (StoredCheckpoints), and those a recomputation may start from the
// client's and the node's alike (CheckpointsKept); the state chain puts them to work (state_chain.h).
// A request's things, as all of them are (node_request.h): each reads only what its methods are given, and sends, logs and
// counts nothing.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include "protocol/common_checkpoint.h"
#include "protocol/msg.h"
#include "protocol/node/membership/node_facts.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"
#include "protocol/settings.h"

struct ProtocolTest;

namespace protocol {

// Where the request's state comes from when this node has none (StateRecovery; "Checkpoints": Get): the attempt's
// start, and the holders of its checkpoint its client told it. Asking the nodes of its shard for a whole state is
// getting there's (StateTransfer).
class StateRecovery {
public:
	// Tell the holders: the holders of this shard's checkpoint the attempt starts from, as its client told it (from the
	// latest poll of this attempt that told any)
	const std::vector<int> &told() const { return told_; }
	bool told_holder(int x) const { return std::find(told_.begin(), told_.end(), x) != told_.end(); }

	// Get: where this node takes the request's state from, with none (start_source, which reads the rest
	// of the request): its own checkpoint of the attempt's start (the empty state among them), or that one it pulls
	// (NO_STATE: it has a state)
	struct Source {
		int32_t step = NO_STATE;
		bool own = false;
	};
	// The holders: whom checkpoint n is pulled from, and who must have said it has not for a dead end: the nodes the
	// directory has on its shard and the layout's storers of it, and, of the attempt's start of this node's shard, those
	// its client told it of
	std::vector<int> holders(const ValueName &n, const NodeFacts &node, int32_t start) const;

	// a new attempt: nothing told of the holders in it
	void attempt_begins() { told_.clear(); }
	// a poll told these holders, of the N nodes
	void holders_told(const std::vector<int> &holders, int N);

private:
	friend struct ::ProtocolTest;
	std::vector<int> told_;
};

}	// namespace protocol
