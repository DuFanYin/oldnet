// Who pushes what a shard makes, of a request on this node (docs/protocol.md, "Pushing"; why each is so: pushing_nodes.cpp):
// by the records this node has of the shard's nodes and its own KV cache. The pushing nodes push by it and the takers wait by
// it for a push, so it is one rule for both. Of getting a value there, not of whether it is right: a push is a hint,
// and what is not pushed is pulled. Its own file: what is changed for speed alone (by rack, slices, multicast)
// changes it and nothing else of a request.
#pragma once
#include <vector>

#include "protocol/msg.h"
#include "protocol/node/membership/node_context.h"
#include "protocol/node/delivery/node_request.h"
#include "protocol/settings.h"

namespace protocol {

// Node x is catching up (as this node knows: of itself at once, of another by its record and its asking for a KV cache).
bool catching_up(const NodeRequest &c, int x, const NodeContext &node);
// How late this node is now, in milliseconds: measured when it tells its neighbours, and told (KvCacheState::tell_late)
int32_t lateness(const NodeRequest &c, const NodeContext &node);
// x pushes what its shard makes (output: what the stage hands on and the checkpoints), one of at most `most` (-1:
// Settings::pushing_nodes) of the shard's nodes in `rack` (-1: all)
bool pushes_by_record(const NodeRequest &c, int x, bool output, int most, int rack, const NodeContext &node);
// how many nodes of a shard push value n
int pushing_nodes_of(const ValueName &n, const Settings &set);
// x pushes n to node y; of the takers, those x pushes n to
bool pushes_to(const NodeRequest &c, int x, const ValueName &n, int y, const NodeContext &node);
std::vector<int> pushed_by(const NodeRequest &c, int x, const ValueName &n, const std::vector<int> &takers, const NodeContext &node);
// x pushes what its shard makes to the takers of its own rack at least (its link up busy so)
bool pushes_here(const NodeRequest &c, int x, bool output, const NodeContext &node);
// x pushes n to this node
bool pushes_value_here(const NodeRequest &c, int x, const ValueName &n, const NodeContext &node);

}	// namespace protocol
