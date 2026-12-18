// A dead end (docs/protocol.md, "Pulling a missing value"; the integrated model's PartDeadEnd, SumDeadEnd, InputDeadEnd):
// a value nobody has and nobody will make again in this attempt, by the answers of the nodes that can have it (what the
// value's record holds: ValueStore::missing). Pure: whom it was asked of is the pulling's (Pulling::dead_end).
#pragma once
#include <vector>

#include "protocol/msg.h"
#include "protocol/node/membership/directory.h"
#include "protocol/node/values/value_store.h"
#include "protocol/value_roles.h"

namespace protocol {

// Value n is at a dead end: every node that can have it and can be pulled from has answered, none with the value,
// and one at least of those that make it is beyond it. Then nobody has it, and its shard's front is past it: nobody
// makes it again in this attempt (a node of the shard behind the front takes the front's whole state). Only a value
// that can be (ValueRoles::may_dead_end). there: the nodes that can have it (Pulling::targets) that are there
bool dead_end(const ValueName &n, const std::vector<int> &there, const Directory &directory, const ValueRoles &r,
	      const ValueStore &values);
// Get: the checkpoint n pulled is at a dead end: every holder that is there (there) has said it has not (one that
// has it and sends it later says it is on its way: not a "no"; one whose pieces of it are here is not asked
// whether it has it)
bool checkpoint_dead_end(const ValueName &n, const std::vector<int> &there, const ValueStore &values);

}	// namespace protocol
