// Pushing as the protocol's core sees it (Pushes): what it needs to know of what comes unasked, said as conclusions.
// The integrated model has no pushing: a value a node holds can be had of it, and the core has it by pulling by name.
// Pushing (protocol/node/pushing/) sends what a node makes to its takers before they ask: an optimization, of which the
// core knows only this, to pull at once what was to come unasked and is missed, to wait while what repairs it comes,
// to wait for a sum whole in place of its partial sums where it comes so, and to ask a node less busy first; and which
// tells it the evidence that a push misses a node. With pushing off nothing comes unasked, and the core pulls a value
// once it has waited for it long enough. The loop hands it to the rules that pull and answer pulls. Each question is
// of a request, by its id: pushing's conclusions read the request whole (its evidence of the others), which pushing
// finds itself, so that the rules asking need not hold it.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/msg.h"
#include "protocol/node/delivery/receiving.h"

namespace protocol {

class Pushes {
public:
	// What should have come of value t unasked is missed, by what came after it from those that send it here: a node
	// that has it, or -1
	virtual int missed(uint32_t request_id, const ValueName &t) const = 0;
	// the nodes whose pushes bring value t here, as the groups say (none with pushing off): a node's word that it has a
	// value it does not push here is not yet the evidence that its push went (PullTiming::has_said)
	virtual std::vector<int> pushed_by(uint32_t request_id, const ValueName &t) const = 0;
	// what is missing of value t (k: what came of it) is still to be made up by what comes unasked: waited for
	virtual bool repair_coming(uint32_t request_id, const ValueName &t, const IncomingValue &k) const = 0;
	// node x's link up is busy with what it pushes of its shard's values: asked last
	virtual bool busy(uint32_t request_id, int x) const = 0;
	// sum s, the sum whole of an all-reduce of this node's stage, comes here unasked, in place of the partial sums
	// it stands for: those waited for as it (PullTiming::pulled_as)
	virtual bool sum_comes(uint32_t request_id, const ValueName &s) const = 0;
	// node or coordinator src pulled value n, which this node made, having waited for it waited_ms (-1: not said): the
	// evidence that the pushes miss src
	virtual void pulled(uint32_t request_id, int src, const ValueName &n, int32_t waited_ms) = 0;
	// what this node says for pushing in its record of the request (RequestStatus::for_pushing; 0: nothing), which pushing
	// alone reads: told in the record (OwnRecord)
	virtual int32_t for_pushing(uint32_t request_id) const = 0;

protected:
	~Pushes() = default;
};

}	// namespace protocol
