// A lost value (docs/protocol.md, "Pulling a missing value"; the integrated model's WillMake, PartLost, OutputLost,
// InputLost): a value nobody has and nobody will make again in this attempt, by the answers of the nodes that can have it
// (the wait's: ValueAnswers). Pure: who can have it is the request's locations, and the first lost of a wait lost_value
// (request/locations.h).
#pragma once
#include <vector>

#include "protocol/msg.h"
#include "protocol/node/membership/directory.h"
#include "protocol/node/values/value_answers.h"
#include "protocol/pieces.h"
#include "protocol/value_roles.h"

namespace protocol {

// Value n is lost: every node that can have it and can be pulled from has answered, none with the value,
// and one at least of those that make it is beyond it. Then nobody has it, and its shard's progress is past it: nobody
// makes it again in this attempt (a node of the shard behind takes the KV cache of the one farthest on). Only a value
// that can be (ValueRoles::may_be_lost). alive: the nodes that can have it (locations) that are alive
bool lost(const ValueName &n, const std::vector<int> &alive, const Directory &directory, const ValueRoles &r,
	  const ValueAnswers &answers);
// The attempt's start: the checkpoint n pulled is lost: every location that is alive (alive) has said it has not (one that
// has it and sends it later says it is in flight: not a "no"; one whose pieces of it are here, of what came of it
// (coming), is not asked whether it has it)
bool checkpoint_lost(const ValueName &n, const std::vector<int> &alive, const ValueAnswers &answers, const IncomingValue *coming);

}	// namespace protocol
