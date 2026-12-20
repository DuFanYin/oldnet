// Where a request's values can be, as this node knows it, and which one it waits for is lost (locations.cpp;
// docs/protocol.md, "Pulling a missing value"; the integrated model's HeldBelieved, PartLost, OutputLost, InputLost):
// definitions of the request whole, drawn on its evidence and the node's (the directory, the others' records, the
// coordinators it heard, the locations its coordinator told). Delivery asks the locations in its order and at its pace
// (Pulling); the loop declares a lost value when the scheduling's policy has it look (Policies::lost_check_due).
#pragma once
#include <map>
#include <optional>
#include <tuple>
#include <vector>

#include "protocol/msg.h"
#include "protocol/node/membership/node_context.h"
#include "protocol/node/request/node_request.h"
#include "protocol/pieces.h"

namespace protocol {

// The nodes that can have value n of request c, by number (its locations). First: the nodes that make it on the shard
// it comes to this node from (its sender; the head's input, its stage's partner), the nodes of this node's own shard,
// a token's and the request's coordinators heard. Wide: every node of the stage that makes it and of the stage that
// takes it (of the head's partial sum of a shard of another stage, the nodes of that shard; of its input, every node
// of the last stage: they make the same bits), and every node whose record says it keeps values it made on the stage
// that makes it (on a shard it left too, until retention lets them go). A checkpoint's, first or wide: the locations
// of its storage (KvCacheSource::locations).
std::vector<int> locations(const NodeRequest &c, const ValueName &n, const NodeContext &node, bool wide);

// The locations of request c's values at one moment (a round of pulling, in which nothing they are drawn from changes):
// the values of one kind of source (ValueRoles::sources; wide, the stage whose values the others' records keep) have
// the same, drawn once; a checkpoint's are drawn each time (its storage's: KvCacheSource::locations)
class Locations {
public:
	Locations(const NodeRequest &c, const NodeContext &node) : c(c), node(node) {}
	const std::vector<int> &of(const ValueName &n, bool wide);
	// ... those alive (Contacts::alive), wide: whose answers say whether n is lost
	const std::vector<int> &alive_of(const ValueName &n);

private:
	using Key = std::tuple<std::vector<int32_t>, std::vector<int32_t>, bool, int32_t, bool>;
	Key key_of(const ValueName &n, bool wide) const;

	const NodeRequest &c;
	const NodeContext &node;
	std::map<Key, std::vector<int>> drawn, alive;
	std::vector<int> checkpoint;
};

// DeclareLost's guard: the first value c waits for that is lost (lost.h: lost, checkpoint_lost), by the answers of its
// locations (wide) that are alive; none: the wait is at a lost value already, or nothing is. incoming: what comes to
// this node in pieces (Receiving::all_incoming): a location whose pieces of the checkpoint come is not asked whether
// it has it
std::optional<ValueName> lost_value(const NodeRequest &c, Locations &places, const NodeContext &node,
				    const std::map<ValueName, IncomingValue> &incoming);

}	// namespace protocol
