// Who pushes what a shard makes, of a request on this node (docs/protocol.md, "Pushing"; why each is so: pushers.cpp):
// by the records this node has of the shard's nodes and its own state. The pushers push by it and the takers wait by
// it for a push, so it is one rule for both. Of getting a value there, not of whether it is right: a push is a hint,
// and what is not pushed is pulled. Its own file: what is changed for speed alone (by domain, slices, multicast)
// changes it and nothing else of a request.
#pragma once
#include <vector>

#include "protocol/msg.h"
#include "protocol/node/membership/node_facts.h"
#include "protocol/node/delivery/node_request.h"
#include "protocol/settings.h"

namespace protocol {

// Node x is catching up (as this node knows: of itself at once, of another by its record and its asking for a state).
bool catching_up(const NodeRequest &c, int x, const NodeFacts &node);
// x pushes what its shard makes (output: what the stage hands on and the checkpoints), one of at most `most` (-1:
// Settings::pushers) of the shard's nodes in `domain` (-1: all)
bool pushes_by_record(const NodeRequest &c, int x, bool output, int most, int domain, const NodeFacts &node);
// how many nodes of a shard push value n
int pushers_of(const ValueName &n, const Settings &set);
// x pushes n to node y; of the takers, those x pushes n to
bool pushes_to(const NodeRequest &c, int x, const ValueName &n, int y, const NodeFacts &node);
std::vector<int> pushed_by(const NodeRequest &c, int x, const ValueName &n, const std::vector<int> &takers, const NodeFacts &node);
// x pushes what its shard makes to the takers of its own domain at least (its link up busy so)
bool pushes_here(const NodeRequest &c, int x, bool output, const NodeFacts &node);
// x pushes n to this node
bool pusher_of(const NodeRequest &c, int x, const ValueName &n, const NodeFacts &node);

}	// namespace protocol
